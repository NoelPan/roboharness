"""Verify the configured object payload using real robot/contact dynamics."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_scene(robot, mass_kg, output, xy=None):
    from sim.robots import TABLETOP_BASE, MODELS
    from scripts.audit_libero_physics import write_xml

    xy = xy or (.245, .31)
    table_z = .765
    root = ET.Element("mujoco", model="payload_" + robot)
    ET.SubElement(root, "include", file=str(TABLETOP_BASE))
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "model", name="arm", file=str(MODELS / "arx_x5/x5.xml"))
    world = ET.SubElement(root, "worldbody")
    body = ET.SubElement(world, "body", name="cube_payload", pos=f"{xy[0]} {xy[1]} {table_z + .026}")
    ET.SubElement(body, "freejoint")
    ET.SubElement(body, "geom", name="payload_geom", type="box", size=".025 .025 .025", mass=str(mass_kg),
                  friction=".8 .005 .0001", rgba=".2 .55 .8 1", solref=".008 1")
    write_xml(root, output)
    return table_z


def run_payload_test(robot, output_dir, *, mass_kg=2.0, render=False, xy=None, approach_deg=None, hold_seconds=2.0):
    from harness.events import EventLog
    from sim.config import CONTROL_DEFAULTS
    from sim.geometry import euler_matrix, axis_rotation
    from sim.motion import Motion
    from sim.simulation import Simulation
    from scripts.audit_libero_physics import Recorder

    output_dir.mkdir(parents=True, exist_ok=True)
    scene = output_dir / f"payload_{robot}.xml"
    make_scene(robot, mass_kg, scene, xy)
    sim = Simulation(scene, copy.deepcopy(CONTROL_DEFAULTS), EventLog(), robot=robot)
    arm = sim.arms.get("right") or sim.arms[None]
    item = next(iter(sim.instances.values()))
    motion = Motion(sim, arm.name)
    recorder = (Recorder(sim.model, output_dir, f"payload_{robot}", [.05, .37, .94], distance=1.5)
                if render else None)
    import mujoco

    welded = any(sim.model.eq_type[e] == mujoco.mjtEq.mjEQ_WELD and item.body in
                 (sim.model.eq_obj1id[e], sim.model.eq_obj2id[e]) for e in range(sim.model.neq))
    result = {"robot": robot, "arm": arm.name or "main", "mass_kg": float(sim.model.body_subtreemass[item.body]),
              "max_payload_kg": arm.max_payload_kg, "hold_seconds": hold_seconds, "phases": [], "object_weld": bool(welded),
              "robot_gravity_compensation_through_actuators": all(sim.model.body_gravcomp[b] == 0 for b in arm.robot_bodies),
              "object_gravity_compensation": float(sim.model.body_gravcomp[item.body])}
    phase, peak_ratio, held_heights = "settle", 0.0, []
    original_step = sim.step

    def sample_step(**kwargs):
        nonlocal peak_ratio
        original_step(**kwargs)
        force = sim.data.actuator_force[arm.arm_actuators]
        cap = np.max(np.abs(sim.model.actuator_forcerange[arm.arm_actuators]), axis=1)
        peak_ratio = max(peak_ratio, float(np.max(np.abs(force) / cap)))
        if phase == "hold":
            held_heights.append(float(sim.data.xpos[item.body, 2]))

    sim.step = sample_step
    try:
        sim.hold(.6)
        start = sim.data.xpos[item.body].copy()
        target = start.copy()
        if approach_deg is None:
            approach_deg = 60 if robot == "piper" else 0
        rotation = euler_matrix([180, 0, -90])
        if approach_deg:
            rotation = axis_rotation(np.array([1., 0, 0]), np.deg2rad(approach_deg)) @ rotation
        arm.contact_instance, arm.active = item, True
        result["initial_object_position_m"] = start.tolist()
        result["approach_deg"] = approach_deg

        def record():
            row = {"phase": phase, "object_position_m": sim.data.xpos[item.body].tolist(),
                   "contact": arm.pad_feedback(), "held": bool(arm.held), "tcp_position_m": arm.tcp.tolist()}
            result["phases"].append(row)
            if recorder:
                recorder.save(sim.data, phase, f"{robot.upper()}: {mass_kg:.1f} kg {phase}, contact-only grasp")

        phase = "open"
        motion.set_opening(arm.max_opening_m)
        phase = "pregrasp"
        motion.move_pose((arm.tcp, arm.tcp_rotation), target + [0, 0, .11], rotation,
                         path="joint", allow_half_turn=True)
        rotation = arm.tcp_rotation.copy()
        record()
        phase = "approach"
        motion.move_pose((arm.tcp, arm.tcp_rotation), target, rotation, path="line")
        record()
        phase = "grasp"
        motion.set_opening(arm.min_opening_m)
        sim.hold(.35)
        record()
        phase = "lift"
        motion.move_pose((arm.tcp, arm.tcp_rotation), target + [0, 0, .10], rotation, path="line")
        record()
        phase = "hold"
        sim.hold(hold_seconds)
        record()
        result["lift_mm"] = float((sim.data.xpos[item.body, 2] - start[2]) * 1000)
        result["minimum_hold_lift_mm"] = (min(held_heights) - start[2]) * 1000
        result["payload_gravity_torque_nm"] = arm.payload_gravity_torque().tolist()
        result["status"] = ("pass" if arm.held and arm.pad_feedback()["bilateral_object_id"] == item.id
                            and result["minimum_hold_lift_mm"] > 80 and not sim.grasp_warnings else "fail")
    except Exception as exc:
        result.update(status="fail", failed_phase=phase, error=str(exc), exception=type(exc).__name__)
        result["failure_contacts"] = [{"geoms": [sim.model.geom(g).name for g in c.geom],
                                       "penetration_mm": float(-c.dist * 1000)}
                                      for c in sim.data.contact if c.dist < -.0005]
    finally:
        result["peak_joint_force_fraction"] = peak_ratio
        result["max_tracking_error_rad"] = sim.max_tracking_error_rad
        result["grasp_warnings"] = sim.grasp_warnings.copy()
        result["mujoco_warnings"] = int(sim.data.warning.number.sum())
        if recorder:
            recorder.close()
        sim.close()
    (output_dir / f"payload_{robot}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def write_payload_report(results, output_dir):
    from scripts.audit_libero_physics import load_catalog

    rows = load_catalog()
    movable = [row for row in rows if row["attachment"]["placement"] == "movable"]
    limit = results[0]["max_payload_kg"]
    maximum = max(row["attachment"]["mass_kg"] for row in movable)
    lines = ["# 仿真负载与质量设置", "",
             f"按用户要求，仿真每臂额定物体负载参考值为 **{limit:g} kg**。物体质量不作为动作拒绝条件；实际能否抓起由接触、摩擦和驱动力限制决定。夹具和机械臂本身的重量另外计入关节力矩预算。", "",
             f"19 个自由物体的估计质量最高为 **{maximum:g} kg**，从重量看全部低于额定负载；最大物体剩余载荷裕量 **{limit - maximum:g} kg**。", "",
             "## 修改的模型质量", "",
             "质量按日常物品和当前模型尺寸估计，非实物标定。杯和餐具按空容器，酱料与小酒瓶按含内容物计；质心和尺寸保持原值，惯量按质量同比例放大。", "",
             "| 编号 | 名称 | 调整前 g | 当前 g |", "|---:|---|---:|---:|"]
    for row in rows:
        a = row["attachment"]
        if "upstream_mass_kg" in a:
            lines.append(f"| {row['number']:02d} | {row['name']} | {a['upstream_mass_kg']*1000:.2f} | {a['mass_kg']*1000:.0f} |")
    lines += ["", "估计清单：[mass_profile.json](../sim/scenes/models/libero/mass_profile.json)。独立抽屉、完整固定柜和大背景书原本不偏轻，保留原质量。", "",
              "## 2 kg 真实接触仿真", "",
              "每个机器人抓取独立的 50 mm 自由测试块并抬升约 100 mm。测试块无 weld、无物体重力补偿；重量通过指尖接触传递给机械臂，关节和夹爪保留有限驱动力。", "",
              "| 机器人 | 负载 kg | 持续夹持 s | 保持阶段最小抬升 mm | 关节峰值力矩 / 限幅 | 结果 |",
              "|---|---:|---:|---:|---:|---|"]
    for result in results:
        lines.append(f"| {result['robot']} | {result['mass_kg']:.1f} | {result['hold_seconds']:g} | "
                     f"{result.get('minimum_hold_lift_mm',0):.1f} | {100*result['peak_joint_force_fraction']:.1f}% | {result['status']} |")
    lines += ["", "数值与各阶段接触反馈见 [payload/](../artifacts/libero_physics/payload/)。测试使用可达的单臂抓取姿态，不代表所有姿态或所有抓取方式都可行。", "",
              "## 控制器与驱动", "",
              "- `control.max_payload_kg=2.0`：作为额定负载参考值展示，不在动作规划、夹爪闭合或接触抓持时做超重拦截。负载补偿使用物体实际质量，关节驱动力仍受限幅。",
              "- X5/Piper 夹爪：驱动限幅统一为 ±50 N，增加闭合预紧，保持原物理行程；指尖接触和双指同步约束调硬，减少高载荷夹持的下滑和左右偏移。50 N 是驱动关节限幅，不是每侧指尖法向力。",
              "- 机械臂自身和持物重力均由关节执行器补偿，补偿扭矩仍受限幅。没有给被抓物体减重或固定位置。闭合过程允许物体自然居中，闭合后继续监测滑移和掉落。", "",
              "大收纳架的外尺寸超过 70–89 mm 夹口，重量合格仍需要合适的抓边、把手或其他抓法。当前质量下的杯把、锅柄、抽屉和容器检查见 [物理报告](../artifacts/libero_physics/report.md)。", "",
              "## 硬件规格与仿真区别", "",
              "2 kg 是本项目用户指定的仿真规格，不能通过修改参数改变真实机械臂额定值。ARX 官网链接的官方商店给出 X5 约 **0.5 kg/臂**；因此本次增强后的 2 kg 仿真不能直接作为真实 X5 的负载认证。",
              "资料：[ARX 官网商店入口](https://www.arx-x.com/#store) · [官方链接的 X5 参数页](https://arx-global.us/#bimanual)。", "",
              "## 复现", "", "```bash", "source /home/pan/venvs/py314/bin/activate",
              "python scripts/apply_libero_masses.py",
              "python scripts/check_robot_payload.py --hold-seconds 10 --render",
              "python scripts/audit_libero_physics.py --render --robot-tests x5 piper",
              "python -m unittest tests.test_robot_payload tests.test_libero_physics",
              "```", ""]
    path = ROOT / "docs/robot_payload.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    return path


def make_payload_summary(output_dir):
    from PIL import Image, ImageDraw, ImageFont

    images = [output_dir / f"payload_{robot}_hold.png" for robot in ("x5", "piper")]
    if not all(path.exists() for path in images):
        return
    canvas = Image.new("RGB", (1280, 540), (243, 246, 249))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 26)
    draw.text((20, 8), "每臂 2 kg 自由测试块：夹持抬升，物体保留重力，未焊接到夹爪", fill=(24,35,49), font=font)
    for index, path in enumerate(images):
        with Image.open(path) as frame:
            canvas.paste(frame.convert("RGB"), (640*index, 54))
    canvas.save(output_dir / "payload_summary.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("x5", "piper"), nargs="+", default=("x5", "piper"))
    parser.add_argument("--mass", type=float, default=2.0)
    parser.add_argument("--hold-seconds", type=float, default=2.0)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/libero_physics/payload")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    success = True
    results = []
    for robot in args.robot:
        result = run_payload_test(robot, args.output_dir, mass_kg=args.mass, render=args.render, hold_seconds=args.hold_seconds)
        success &= result["status"] == "pass"
        results.append(result)
        print(f"{robot}: {result['status']}, lift={result.get('lift_mm',0):.1f} mm, "
              f"phase={result.get('failed_phase','complete')}, error={result.get('error','none')}", flush=True)
    if set(args.robot) == {"x5", "piper"}:
        print(write_payload_report(results, args.output_dir))
        if args.render:
            make_payload_summary(args.output_dir)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
