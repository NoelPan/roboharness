"""Exercise a native cup handle with the project's full robot and controller.

This records the attempted poses and failures as well as successes. It does
not weaken collision/tracking checks or modify robot/object collision masks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run_probe(robot, output_dir, *, render=False):
    sys.path.insert(0, str(ROOT))
    from harness.config import DEFAULTS
    from harness.events import EventLog
    from sim.geometry import axis_rotation, euler_matrix
    from sim.motion import Motion
    from sim.robots import SCENES
    from sim.simulation import Simulation
    from scripts.audit_libero_physics import Recorder

    output_dir.mkdir(parents=True, exist_ok=True)
    sim = Simulation(SCENES["libero"], DEFAULTS["control"], EventLog(), robot=robot)
    recorder = (Recorder(sim.model, output_dir, f"full_robot_{robot}", [0, .35, .94], distance=1.7)
                if render else None)
    phase = "settle"
    result = {"robot": robot, "arm": "right", "scene": str(SCENES["libero"].relative_to(ROOT)),
              "timestep_s": float(sim.model.opt.timestep), "phases": []}
    try:
        sim.hold(.5)
        arm = sim.arms["right"]
        motion = Motion(sim, "right")
        cup = sim.data.body("libero_mug_object")
        start = cup.xpos.copy()
        item = next(item for item in sim.instances.values() if item.body == cup.id)
        arm.contact_instance, arm.active = item, True
        target = cup.xpos + cup.xmat.reshape(3, 3) @ np.array([.05474, .00109, .09435])
        # The native X5 and Piper jaws close on different TCP axes.
        rotation = euler_matrix([180, 0, -90 if robot == "x5" else 0])
        result["requested_grasp_tcp_m"] = target.tolist()
        result["requested_grasp_euler_deg"] = [180, 0, -90 if robot == "x5" else 0]

        def record():
            row = {"phase": phase, "tcp_m": arm.tcp.tolist(), "cup_position_m": cup.xpos.tolist(),
                   "contact": arm.pad_feedback(), "held": bool(arm.held)}
            result["phases"].append(row)
            if recorder:
                recorder.save(sim.data, phase, f"Full {robot.upper()}: {phase}, bilateral={row['contact']['status'] == 'bilateral_contact'}")

        phase = "open"
        motion.set_opening(arm.max_opening_m)
        record()
        phase = "pregrasp"
        motion.move_pose((arm.tcp, arm.tcp_rotation), target + [0, 0, .10], rotation,
                         path="joint", allow_half_turn=True)
        rotation = arm.tcp_rotation.copy()
        record()
        phase = "approach"
        motion.move_pose((arm.tcp, arm.tcp_rotation), target, rotation, path="line")
        record()
        phase = "grasp"
        motion.set_opening(arm.min_opening_m)
        sim.hold(.3)
        record()
        phase = "lift"
        motion.move_pose((arm.tcp, arm.tcp_rotation), target + [0, 0, .12], rotation, path="line")
        sim.hold(.3)
        result["lift_mm"] = float((cup.xpos[2] - start[2]) * 1000)
        record()
        phase = "carry"
        motion.move_pose((arm.tcp, arm.tcp_rotation), np.array([.23, .25, .98]), rotation, path="line")
        sim.hold(.2)
        record()
        phase = "tilt"
        tilt = axis_rotation(np.array([0, 1., 0]), math.radians(-110)) @ rotation
        motion.move_pose((arm.tcp, arm.tcp_rotation), arm.tcp, tilt, path="auto")
        sim.hold(.3)
        result["tilt_deg"] = math.degrees(math.acos(np.clip(cup.xmat.reshape(3, 3)[2, 2], -1, 1)))
        record()
        result["status"] = "pass" if arm.held and result["lift_mm"] > 100 and result["tilt_deg"] > 100 else "fail"
    except Exception as exc:
        result.update(status="attempt_failed", failed_phase=phase, error=str(exc), exception=type(exc).__name__)
        result["failure_contacts"] = [
            {"geoms": [sim.model.geom(g).name for g in contact.geom],
             "penetration_mm": float(-contact.dist * 1000)}
            for contact in sim.data.contact if contact.dist < -.0001
        ]
        if phase == "tilt" and result.get("lift_mm", 0) > 100:
            result["status"] = "grasp_lift_pass_tilt_failed"
        if recorder:
            recorder.save(sim.data, "failure", f"Full {robot.upper()}: {phase} stopped; see JSON for measured failure")
    finally:
        result["grasp_warnings"] = sim.grasp_warnings.copy()
        result["max_tracking_error_rad"] = sim.max_tracking_error_rad
        result["warnings"] = int(sim.data.warning.number.sum())
        result["interpretation"] = "One specified native-scene trajectory; failure does not prove all grasp poses are unreachable"
        if recorder:
            recorder.close()
        sim.close()
    (output_dir / f"full_robot_{robot}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("x5", "piper"), default="x5")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/libero_physics")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    result = run_probe(args.robot, args.output_dir, render=args.render)
    print(f"{args.robot}: {result['status']}; lift={result.get('lift_mm', 0):.1f} mm; "
          f"failed phase={result.get('failed_phase', 'none')}")
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
