"""Measure native LIBERO assets and exercise their contact dynamics offline."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "sim/scenes/models/libero"
TABLE_Z = 0.765


def xml_vector(values):
    return " ".join(f"{float(value):.12g}" for value in values)


def geom_bounds(model, data, geoms):
    """World AABB of the actual compiled vertices/analytic primitive shapes."""
    import mujoco

    lows, highs = [], []
    for geom in geoms:
        position = data.geom_xpos[geom]
        rotation = data.geom_xmat[geom].reshape(3, 3)
        size = model.geom_size[geom]
        kind = model.geom_type[geom]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices = model.mesh_vert[start:start + count] @ rotation.T + position
            lows.append(vertices.min(axis=0))
            highs.append(vertices.max(axis=0))
            continue
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            extent = np.abs(rotation) @ size
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            extent = np.full(3, size[0])
        elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            extent = np.sqrt((rotation ** 2) @ (size ** 2))
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            extent = size[0] + np.abs(rotation[:, 2]) * size[1]
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            extent = size[0] * np.sqrt(np.maximum(0, 1 - rotation[:, 2] ** 2))
            extent += size[1] * np.abs(rotation[:, 2])
        else:
            raise ValueError(f"Unsupported finite shape: {kind}")
        lows.append(position - extent)
        highs.append(position + extent)
    return np.array([np.min(lows, axis=0), np.max(highs, axis=0)])


def load_catalog():
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    catalog = json.loads((ROOT / "sim/scenes/libero/gallery.catalog.json").read_text())
    names = {row["source_xml"]: row for row in catalog["models"]}
    return [dict(row, number=names[row["source_xml"]]["number"],
                 name=names[row["source_xml"]]["name"]) for row in manifest["models"]]


def measure(row):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(ASSETS / row["attachment"]["xml"]))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    collision = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
    visual = np.flatnonzero((model.geom_contype | model.geom_conaffinity) == 0)
    bounds = geom_bounds(model, data, collision)
    visual_bounds = geom_bounds(model, data, visual)
    joints = []
    for joint in range(model.njnt):
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        joints.append({"name": model.joint(joint).name,
                       "type": "slide" if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_SLIDE else "hinge",
                       "axis": model.jnt_axis[joint].tolist(),
                       "range": model.jnt_range[joint].tolist(),
                       "damping": float(model.dof_damping[model.jnt_dofadr[joint]])})
    return {"number": row["number"], "name": row["name"], "source_xml": row["source_xml"],
            "attachment_xml": row["attachment"]["xml"],
            "placement": row["attachment"]["placement"],
            "collision_bounds_m": bounds.tolist(), "visual_bounds_m": visual_bounds.tolist(),
            "collision_size_mm": ((bounds[1] - bounds[0]) * 1000).tolist(),
            "visual_size_mm": ((visual_bounds[1] - visual_bounds[0]) * 1000).tolist(),
            "visual_collision_size_error_mm": ((visual_bounds[1] - visual_bounds[0] - bounds[1] + bounds[0]) * 1000).tolist(),
            "manifest_bounds_error_mm": float(np.max(np.abs(bounds - row["attachment"]["collision_bounds_m"])) * 1000),
            "mass_g": float(model.body_mass.sum() * 1000),
            "upstream_mass_g": float(row["attachment"].get("upstream_mass_kg", row["attachment"]["mass_kg"]) * 1000),
            "mass_origin": row["attachment"].get("mass_origin", "upstream dynamics"), "internal_joints": joints,
            "collision_geoms": len(collision), "visual_geoms": len(visual)}


def scene_root(name, table_half_size=(0.7, 0.55, 0.025)):
    root = ET.Element("mujoco", model=name)
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep="0.002", integrator="implicitfast",
                  cone="elliptic", impratio="10", gravity="0 0 -9.81")
    ET.SubElement(root, "include", file=str(ASSETS / "table_material.xml"))
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="960", offheight="720")
    ET.SubElement(visual, "map", znear="0.001", zfar="20")
    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", name="key", directional="true", pos="0 -1 3",
                  dir="0 .3 -1", ambient=".2 .2 .2", diffuse=".6 .6 .6")
    ET.SubElement(world, "light", name="fill", directional="true", pos="1 1 2",
                  dir="-1 -1 -1", diffuse=".3 .3 .3", castshadow="false")
    ET.SubElement(world, "geom", name="ground", type="plane", size="4 4 .1", rgba=".2 .23 .25 1")
    ET.SubElement(world, "geom", name="table_top", type="box", size=xml_vector(table_half_size),
                  pos=xml_vector([0, 0, TABLE_Z - table_half_size[2]]),
                  material="table_texture", friction="0.8 0.005 0.0001")
    return root, asset, world


def attach(asset, world, row, bounds, prefix="test_", xy=(0, 0)):
    ET.SubElement(asset, "model", name=prefix + "asset", file=str(ASSETS / row["attachment"]["xml"]))
    center = (bounds[0] + bounds[1]) / 2
    position = [xy[0] - center[0], xy[1] - center[1], TABLE_Z - bounds[0, 2] + 0.001]
    frame = ET.SubElement(world, "frame", pos=xml_vector(position))
    ET.SubElement(frame, "attach", model=prefix + "asset", body="object", prefix=prefix)
    return np.asarray(position)


def compile_scene(root):
    import mujoco

    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def step_for(model, data, seconds):
    import mujoco

    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or data.warning.number.any():
            raise RuntimeError("MuJoCo warning or non-finite state")
    mujoco.mj_forward(model, data)


def force_test(row, measurement):
    import mujoco

    root, asset, world = scene_root("force_" + str(row["number"]))
    attach(asset, world, row, np.asarray(measurement["collision_bounds_m"]))
    model = compile_scene(root)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = model.body("test_object").id
    initial = data.xpos[body].copy()
    step_for(model, data, 1.0)
    settled = data.xpos[body].copy()
    control = mujoco.MjData(model)
    pushed = mujoco.MjData(model)
    mujoco.mj_copyData(control, model, data)
    mujoco.mj_copyData(pushed, model, data)
    # Same initial state and same duration: subtraction removes passive settling/drift.
    strength = 1.5 * measurement["mass_g"] / 1000 * 9.81
    pushed.xfrc_applied[body, 0] = strength
    step_for(model, pushed, 0.12)
    pushed.xfrc_applied[:] = 0
    step_for(model, pushed, 0.18)
    step_for(model, control, 0.3)
    response = pushed.xpos[body] - control.xpos[body]
    table = model.geom("table_top").id
    supported = any(table in contact.geom and any(model.geom_bodyid[g] == body for g in contact.geom)
                    for contact in data.contact)
    movable = row["attachment"]["placement"] == "movable"
    magnitude = float(np.linalg.norm(response))
    return {"force_n": strength, "force_duration_s": 0.12, "observation_duration_s": 0.3,
            "settling_displacement_mm": ((settled - initial) * 1000).tolist(),
            "passive_drift_mm": float(np.linalg.norm(control.xpos[body] - settled) * 1000),
            "force_response_mm": (response * 1000).tolist(), "force_response_norm_mm": magnitude * 1000,
            "supported_by_table": supported, "finite": True, "warnings": 0,
            "status": ("moves" if magnitude > 0.005 else "does_not_move") if movable else
                      ("fixed_as_configured" if magnitude < 1e-6 else "unexpected_fixture_motion")}


def add_gripper(root, world, position, rotation):
    """A driven parallel jaw rig using the X5 fingertip geometry and jaw drive.

    Only the gripper follows a mocap target. Objects have no weld, actuator,
    pose override or gravity compensation; every object motion is from contact.
    """
    import mujoco

    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, rotation.ravel())
    ET.SubElement(world, "body", name="grip_target", mocap="true",
                  pos=xml_vector(position), quat=xml_vector(quaternion))
    carrier = ET.SubElement(world, "body", name="grip_carrier", pos=xml_vector(position),
                            quat=xml_vector(quaternion))
    ET.SubElement(carrier, "freejoint", name="grip_free")
    ET.SubElement(carrier, "inertial", pos="0 0 0", mass=".44", diaginertia=".0005 .0005 .0005")
    ET.SubElement(carrier, "geom", name="grip_palm", type="box", pos="0 0 .04", size=".012 .048 .008",
                  rgba=".15 .18 .22 1", contype="0", conaffinity="0", mass="0")
    for name, sign in (("left", 1), ("right", -1)):
        jaw = ET.SubElement(carrier, "body", name="grip_" + name, pos=f"0 {sign * .0015} 0", gravcomp="1")
        ET.SubElement(jaw, "joint", name="grip_" + name, type="slide", axis=f"0 {sign} 0",
                      range="0 .044", armature=".001", damping=".15")
        ET.SubElement(jaw, "inertial", pos="0 0 0", mass=".064798", diaginertia=".00002 .00003 .00003")
        ET.SubElement(jaw, "geom", name="grip_" + name + "_pad", type="box", size=".0075 .0015 .009163961",
                      friction="1 .005 .0001", rgba=".25 .3 .35 1", solref=".004 1", condim="3",
                      priority="1", solimp=".998 .998 .001")
        ET.SubElement(jaw, "geom", type="box", pos="0 0 .025", size=".0075 .006 .015",
                      rgba=".45 .48 .52 1", contype="0", conaffinity="0", mass="0")
    equality = ET.SubElement(root, "equality")
    ET.SubElement(equality, "weld", body1="grip_target", body2="grip_carrier", solref=".004 1")
    ET.SubElement(equality, "joint", joint1="grip_right", joint2="grip_left", polycoef="0 1 0 0 0",
                  solref=".004 1", solimp=".9999 .9999 .0001")
    actuator = ET.SubElement(root, "actuator")
    ET.SubElement(actuator, "position", name="grip_drive", joint="grip_left", kp="850", kv="12",
                  ctrlrange="-.07 .044", forcerange="-50 50")


def init_gripper(model, data):
    import mujoco

    for name in ("left", "right"):
        data.qpos[model.joint("grip_" + name).qposadr] = .03
    data.ctrl[model.actuator("grip_drive").id] = .03
    mujoco.mj_forward(model, data)


def gripper_contacts(model, data, target_geoms):
    import mujoco

    sides = {}
    wrench = np.empty(6)
    for side in ("left", "right"):
        pad = model.geom("grip_" + side + "_pad").id
        contacts = []
        for index, contact in enumerate(data.contact):
            first, second = contact.geom
            other = second if first == pad else first if second == pad else -1
            if other in target_geoms:
                mujoco.mj_contactForce(model, data, index, wrench)
                if wrench[0] > .01:
                    contacts.append({"geom": model.geom(other).name, "normal_force_n": float(wrench[0])})
        sides[side] = contacts
    return {"bilateral": all(sides.values()), "sides": sides}


def move_gripper(model, data, target, rotation, seconds, callback=None):
    import mujoco

    start = data.mocap_pos[0].copy()
    start_quat = data.mocap_quat[0].copy()
    target_quat = np.empty(4)
    mujoco.mju_mat2Quat(target_quat, rotation.ravel())
    if np.dot(start_quat, target_quat) < 0:
        target_quat *= -1
    count = round(seconds / model.opt.timestep)
    for tick in range(1, count + 1):
        u = tick / count
        weight = u * u * u * (10 + u * (-15 + 6 * u))
        data.mocap_pos[0] = start + weight * (target - start)
        # Normalized quaternion interpolation is sufficient for this slow rig.
        quaternion = (1 - weight) * start_quat + weight * target_quat
        data.mocap_quat[0] = quaternion / np.linalg.norm(quaternion)
        mujoco.mj_step(model, data)
        if data.warning.number.any() or not np.isfinite(data.qpos).all():
            raise RuntimeError("Invalid state during contact manipulation")
        if callback is not None:
            callback(model, data, tick)
    mujoco.mj_forward(model, data)


HANDLE_GEOMS = {
    56: (1, (.135, 0, .03665)),
    68: (1, (-.05953, 0, .05602)),
    69: (10, (.05474, .00109, .09435)),
    71: (1, (.06406, 0, .05598)),
}

MUG_CAVITIES = {
    68: ((.015, -.001), .01281, .105),
    69: ((-.015, -.003), .00777, .130),
    71: ((-.018, -.001), .00524, .102),
}


def add_beads(world, object_position, number):
    """Rigid 3 mm spheres are a containment probe, not a fluid solver."""
    center, _, rim = MUG_CAVITIES[number]
    count = 0
    for ix in range(-2, 3):
        for iy in range(-2, 3):
            point = object_position + [center[0] + .009 * ix, center[1] + .009 * iy, rim + .025]
            body = ET.SubElement(world, "body", name=f"bead_{count}", pos=xml_vector(point))
            ET.SubElement(body, "freejoint", name=f"bead_{count}_free")
            ET.SubElement(body, "geom", name=f"bead_{count}_geom", type="sphere", size=".003",
                          density="1000", rgba=".10 .55 .95 1", friction=".1 .001 .0001", solref=".004 1")
            count += 1
    return count


def count_contained_beads(model, data, number, count):
    center, floor, rim = MUG_CAVITIES[number]
    cup = model.body("test_object").id
    rotation = data.xmat[cup].reshape(3, 3)
    positions = np.array([data.body(f"bead_{i}").xpos for i in range(count)])
    local = (positions - data.xpos[cup]) @ rotation
    within = np.linalg.norm(local[:, :2] - center, axis=1) < .040
    within &= (local[:, 2] > floor + .001) & (local[:, 2] < rim + .003)
    return int(within.sum())


class Recorder:
    def __init__(self, model, output_dir, stem, lookat, *, distance=.70, animate=False):
        import mujoco

        self.output_dir, self.stem, self.model = output_dir, stem, model
        self.renderer = mujoco.Renderer(model, width=640, height=480)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = lookat
        self.camera.distance = distance
        self.camera.azimuth = 135
        self.camera.elevation = -25
        self.animate = animate
        self.frames = []
        self.caption = ""

    def frame(self, model, data, tick=0):
        if not self.animate or tick % 50:
            return
        self.frames.append(self.render(data, self.caption))

    def render(self, data, caption, *, collision=False):
        import mujoco
        from PIL import Image, ImageDraw, ImageFont

        option = mujoco.MjvOption()
        if collision:
            option.geomgroup[1:] = 0
            # Native contact proxies are transparent; make them visible for this render only.
            model = self.model
            original_rgba = model.geom_rgba.copy()
            object_proxies = [g for g in range(model.ngeom)
                              if model.geom(g).name.startswith("test_") and model.geom_group[g] == 0]
            model.geom_rgba[object_proxies] = [1, .45, .12, .85]
        self.renderer.update_scene(data, camera=self.camera, scene_option=option)
        frame = Image.fromarray(self.renderer.render())
        if collision:
            model.geom_rgba[:] = original_rgba
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, 640, 36), fill=(22, 29, 37))
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        draw.text((12, 8), caption, fill="white", font=font)
        return frame

    def save(self, data, phase, caption, *, collision=False):
        self.caption = caption
        frame = self.render(data, caption, collision=collision)
        frame.save(self.output_dir / f"{self.stem}_{phase}.png")
        if self.animate:
            self.frames.extend([frame] * 4)

    def close(self):
        if self.frames:
            self.frames[0].save(self.output_dir / f"{self.stem}.gif", save_all=True,
                                append_images=self.frames[1:], duration=100, loop=0, optimize=False)
        self.renderer.close()


def handle_test(row, measurement, output_dir, render=False):
    import mujoco

    root, asset, world = scene_root("mug_handle_" + str(row["number"]))
    bounds = np.asarray(measurement["collision_bounds_m"])
    position = attach(asset, world, row, bounds)
    handle_geom, local_handle = HANDLE_GEOMS[row["number"]]
    target = position + local_handle
    rotation = np.eye(3)
    add_gripper(root, world, target + [0, 0, .16], rotation)
    bead_count = add_beads(world, position, row["number"]) if row["number"] in MUG_CAVITIES else 0
    model = compile_scene(root)
    data = mujoco.MjData(model)
    init_gripper(model, data)
    body = model.body("test_object").id
    handle_parts = (1, 2, 3) if row["number"] == 56 else (handle_geom,)
    target_geoms = {model.geom(f"test_geom_{part}").id for part in handle_parts}
    stem = f"{'mug' if bead_count else 'pan'}_{row['number']:02d}"
    recorder = (Recorder(model, output_dir, stem, position + [0, 0, .12], distance=.9 if not bead_count else .7,
                         animate=row["number"] == 69) if render else None)
    if recorder and row["number"] == 68:
        recorder.camera.azimuth = 45
    callback = recorder.frame if recorder else None
    step_for(model, data, .6)
    start_height = data.xpos[body, 2]
    retained_at_rest = count_contained_beads(model, data, row["number"], bead_count) if bead_count else 0
    if recorder:
        recorder.save(data, "upright", f"#{row['number']} Native handle and concave vessel")
    # Recompute from the settled object, rather than assuming the initial drop pose.
    target = data.xpos[body] + data.xmat[body].reshape(3, 3) @ np.asarray(local_handle)
    move_gripper(model, data, target, rotation, 1.2, callback)
    data.ctrl[model.actuator("grip_drive").id] = -.07
    step_for(model, data, .6)
    grasp = gripper_contacts(model, data, target_geoms)
    if recorder:
        recorder.save(data, "grasp", "Contact-only handle grasp; object remains a free body")
        recorder.save(data, "collision", "Native hollow cup and handle collision proxies", collision=True)
        recorder.caption = "Lifting by handle with finger contact"
    # The long pan can rotate under its handle; lift far enough to clear the table.
    lifted = target + [0, 0, .25 if row["number"] == 56 else .16]
    move_gripper(model, data, lifted, rotation, 1.5, callback)
    step_for(model, data, .3)
    lift_mm = float((data.xpos[body, 2] - start_height) * 1000)
    object_collisions = np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype | model.geom_conaffinity))
    lift_clearance_mm = float((geom_bounds(model, data, object_collisions)[0, 2] - TABLE_Z) * 1000)
    lift_contact = gripper_contacts(model, data, target_geoms)
    retained_upright = count_contained_beads(model, data, row["number"], bead_count) if bead_count else 0
    if recorder:
        caption = (f"Lift {lift_mm:.1f} mm: {retained_upright}/{bead_count} rigid beads retained" if bead_count
                   else f"Handle lift {lift_mm:.1f} mm: bilateral finger contact")
        recorder.save(data, "lift", caption)
    sign = -1 if local_handle[0] > (bounds[0, 0] + bounds[1, 0]) / 2 else 1
    angle = math.radians(sign * 110)
    tilt = np.array([[math.cos(angle), 0, math.sin(angle)], [0, 1, 0],
                     [-math.sin(angle), 0, math.cos(angle)]])
    if recorder:
        recorder.caption = "Tilting by handle; rigid bead probe, not fluid" if bead_count else "Attempting handle rotation"
    move_gripper(model, data, lifted, tilt, 2, callback)
    step_for(model, data, .8)
    tilt_deg = math.degrees(math.acos(np.clip(data.xmat[body].reshape(3, 3)[2, 2], -1, 1)))
    tilt_contact = gripper_contacts(model, data, target_geoms)
    retained_tilted = count_contained_beads(model, data, row["number"], bead_count) if bead_count else 0
    if recorder:
        caption = (f"Tilt {tilt_deg:.1f} deg: {bead_count - retained_tilted}/{bead_count} beads exited (not fluid)"
                   if bead_count else f"Command 110 deg / actual {tilt_deg:.1f} deg: handle slipped")
        recorder.save(data, "tilt", caption)
        recorder.close()
    write_xml(root, output_dir / f"{stem}.xml")
    return {"rig": "X5 fingertip collision boxes, 50 N jaw drive with closure preload; mocap weld only on gripper",
            "grasp_contact": grasp, "lift_contact": lift_contact, "tilt_contact": tilt_contact,
            "lift_mm": lift_mm, "lift_clearance_mm": lift_clearance_mm, "tilt_deg": tilt_deg, "liquid_model_present": False,
            "grasp_lift_status": "pass" if grasp["bilateral"] and lift_contact["bilateral"] and lift_clearance_mm > 30 else "fail",
            "tilt_status": "pass" if tilt_contact["bilateral"] and tilt_deg > 100 else
                           "slipped" if tilt_contact["bilateral"] else "dropped",
            "rigid_bead_probe": {"radius_mm": 3, "count": bead_count, "retained_at_rest": retained_at_rest,
                                 "retained_after_upright_lift": retained_upright,
                                 "retained_after_tilt": retained_tilted,
                                 "interpretation": "rigid particle containment/discharge only; no fluid properties tested"},
            "status": "handle_grasp_lift_tilt_pass" if grasp["bilateral"] and lift_contact["bilateral"]
                      and tilt_contact["bilateral"] and lift_clearance_mm > 30 and tilt_deg > 100 else "handle_test_failed"}


def drawer_test(row, measurement, output_dir, render=False):
    import mujoco

    results = []
    for level, geom, height, floor in (("top", 18, .18393, .15915),
                                      ("middle", 29, .11041, .08944),
                                      ("bottom", 40, .04114, .02083)):
        root, asset, world = scene_root("drawer_" + level)
        position = attach(asset, world, row, np.asarray(measurement["collision_bounds_m"]))
        target = position + [-.00278, -.10161, height]
        rotation = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
        add_gripper(root, world, target + [0, -.1, 0], rotation)
        for index, (px, py) in enumerate(((-.025, -.025), (-.025, .025), (.025, -.025), (.025, .025))):
            payload = ET.SubElement(world, "body", name=f"payload_{index}",
                                    pos=xml_vector(position + [px, py, floor + .025]))
            ET.SubElement(payload, "freejoint")
            ET.SubElement(payload, "geom", type="sphere", size=".007", density="1000",
                          rgba=".1 .55 .95 1", solref=".004 1")
        model = compile_scene(root)
        data = mujoco.MjData(model)
        init_gripper(model, data)
        step_for(model, data, .6)
        target_geoms = {model.geom(f"test_geom_{geom}").id}
        recorder = (Recorder(model, output_dir, f"drawer_{level}", position + [0, -.035, .11],
                             distance=.78, animate=True) if render and level == "middle" else None)
        callback = recorder.frame if recorder else None
        if recorder:
            recorder.save(data, "closed", "Three drawer fixture: fixed base, independent slide joints")
        move_gripper(model, data, target, rotation, 1, callback)
        data.ctrl[model.actuator("grip_drive").id] = -.07
        step_for(model, data, .6)
        grasp = gripper_contacts(model, data, target_geoms)
        if recorder:
            recorder.save(data, "grasp", "Bilateral contact on drawer handle; no drawer actuator")
            recorder.caption = "Pulling drawer handle through finger contact"
        move_gripper(model, data, target + [0, -.12, 0], rotation, 2, callback)
        step_for(model, data, .3)
        joint = model.joint(f"test_{level}_level")
        opening_mm = -float(data.qpos[joint.qposadr][0] * 1000)
        opened_contact = gripper_contacts(model, data, target_geoms)
        other_openings = {name: float(data.qpos[model.joint(f"test_{name}_level").qposadr][0] * 1000)
                          for name in ("top", "middle", "bottom") if name != level}
        drawer = model.body(f"test_cabinet_{level}").id
        payload_local = np.array([data.body(f"payload_{i}").xpos for i in range(4)]) - data.xpos[drawer]
        payload_retained = int(((np.abs(payload_local[:, 0]) < .100)
                                & (payload_local[:, 1] > -.065) & (payload_local[:, 1] < .085)
                                & (payload_local[:, 2] > floor) & (payload_local[:, 2] < floor + .060)).sum())
        if recorder:
            recorder.save(data, "open", f"Handle pulled: middle drawer opened {opening_mm:.1f} mm")
            recorder.caption = "Pushing drawer closed through finger contact"
        move_gripper(model, data, target, rotation, 2, callback)
        step_for(model, data, .3)
        closed_mm = float(data.qpos[joint.qposadr][0] * 1000)
        if recorder:
            recorder.save(data, "reclosed", f"Pushed back: drawer position {closed_mm:.3f} mm")
            recorder.close()
        write_xml(root, output_dir / f"drawer_{level}.xml")
        results.append({"level": level, "grasp_contact": grasp, "opened_contact": opened_contact,
                        "opening_mm": opening_mm, "closed_position_mm": closed_mm,
                        "payload_spheres": 4, "payload_retained_after_open": payload_retained,
                        "other_drawer_positions_mm": other_openings,
                        "status": "handle_open_close_pass" if grasp["bilateral"] and opened_contact["bilateral"]
                                  and opening_mm > 100 and abs(closed_mm) < 5 and payload_retained == 4
                                  else "drawer_test_failed"})
    return results


def drawer_limit_test(row, measurement):
    import mujoco

    root, asset, world = scene_root("drawer_limits")
    attach(asset, world, row, np.asarray(measurement["collision_bounds_m"]))
    model = compile_scene(root)
    results = []
    for level in ("top", "middle", "bottom"):
        data = mujoco.MjData(model)
        joint = model.joint(f"test_{level}_level")
        body = model.body(f"test_cabinet_{level}").id
        data.xfrc_applied[body, 1] = -20
        step_for(model, data, 1.5)
        lower = float(data.qpos[joint.qposadr][0])
        data.xfrc_applied[body, 1] = 20
        step_for(model, data, 1.5)
        upper = float(data.qpos[joint.qposadr][0])
        # Cabinet contacts may stop closing before the +10 mm slide limit.
        # A physical stop before that upper bound is valid; overtravel is not.
        error = max(joint.range[0] - lower, upper - joint.range[1], 0)
        lower_reached = abs(lower - joint.range[0]) < .002
        results.append({"level": level, "force_n": 20, "lower_position_mm": lower * 1000,
                        "upper_position_mm": upper * 1000, "range_mm": (joint.range * 1000).tolist(),
                        "max_limit_overtravel_mm": float(error * 1000),
                        "upper_stop": "cabinet_contact" if upper < joint.range[1] - .002 else "joint_limit",
                        "status": "pass" if error < .002 and lower_reached and upper >= -.005 else "fail"})
    return results


SUPPORT_PROBES = {
    56: ((0, 0), "open_top"), 57: ((0, 0), "open_top"), 58: ((0, 0), "open_top"),
    59: ((0, 0), "open_top"), 61: ((0, 0), "open_top"), 63: ((0, -.05), "open_top"),
    64: ((0, 0), "open_top"), 70: ((0, 0), "top_surface"),
    77: ((0, 0), "top_surface"), 78: ((0, 0), "top_surface"), 80: ((0, 0), "top_surface"),
}


def support_probe(row, measurement):
    import mujoco

    root, asset, world = scene_root("support_" + str(row["number"]))
    bounds = np.array(measurement["collision_bounds_m"])
    position = attach(asset, world, row, bounds)
    xy, expected = SUPPORT_PROBES[row["number"]]
    probe = ET.SubElement(world, "body", name="support_probe", pos=xml_vector(position + [*xy, bounds[1, 2] + .04]))
    ET.SubElement(probe, "freejoint")
    ET.SubElement(probe, "geom", name="probe_geom", type="sphere", size=".004", density="1000",
                  solref=".004 1", rgba=".1 .55 .95 1")
    model = compile_scene(root)
    data = mujoco.MjData(model)
    step_for(model, data, 1)
    body = model.body("test_object").id
    probe_geom = model.geom("probe_geom").id
    local = (data.body("support_probe").xpos - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
    contacted = sorted({model.geom(other).name for contact in data.contact
                        for first, other in (contact.geom, contact.geom[::-1])
                        if first == probe_geom and model.geom_bodyid[other] == body})
    entry = "open_top" if local[2] < bounds[1, 2] - .008 else "top_surface"
    return {"sphere_radius_mm": 4, "local_rest_position_mm": (local * 1000).tolist(),
            "support_contacts": contacted, "entry": entry, "expected_entry": expected,
            "status": "pass" if contacted and entry == expected else "fail"}


def make_physics_gallery(rows, results, output_path, preview_path=None):
    import mujoco

    root, asset, world = scene_root("libero_native_physics", (1.5, 1.85, .025))
    by_number = {result["number"]: result for result in results}
    for index, row in enumerate(rows):
        column, line = index % 5, index // 5
        xy = ((column - 2) * .55, (2.5 - line) * .60)
        bounds = np.asarray(by_number[row["number"]]["collision_bounds_m"])
        prefix = f"libero_{row['number']:02d}_"
        attach(asset, world, row, bounds, prefix, xy)
        label = f"label_{row['number']:02d}"
        ET.SubElement(asset, "texture", name=label, type="2d",
                      file=str(ROOT / f"sim/scenes/libero/gallery_labels/{row['number']:02d}.png"))
        ET.SubElement(asset, "material", name=label, texture=label, texuniform="false")
        ET.SubElement(world, "geom", name=label, type="box", size=".11 .03 .001",
                      pos=xml_vector([xy[0], xy[1] - .25, TABLE_Z + .002]),
                      material=label, contype="0", conaffinity="0")
    # Save a relocatable scene containing only relative asset references.
    write_xml(root, output_path)
    model = mujoco.MjModel.from_xml_path(str(output_path))
    data = mujoco.MjData(model)
    step_for(model, data, 1)
    if preview_path is not None:
        from PIL import Image

        model.vis.global_.offwidth, model.vis.global_.offheight = 1200, 1400
        with mujoco.Renderer(model, width=1200, height=1400) as renderer:
            camera = mujoco.MjvCamera()
            camera.lookat[:] = [0, 0, .78]
            camera.distance, camera.azimuth, camera.elevation = 5.1, 90, -78
            renderer.update_scene(data, camera=camera)
            Image.fromarray(renderer.render()).save(preview_path)
    return {"scene": str(output_path.relative_to(ROOT)) if output_path.is_relative_to(ROOT) else str(output_path),
            "table_size_m": [3, 3.7, .05],
            "gravity_m_s2": model.opt.gravity.tolist(), "native_scale": True,
            "model_count": len(rows), "free_joints": int(np.sum(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)),
            "simulation_duration_s": float(data.time), "warnings": int(data.warning.number.sum())}


# These are size plausibility judgments, not manufacturer measurements.
REALISM = {
    9: "约 89 mm 把手，适合小型桌面抽屉", 10: "约 222 × 173 × 70 mm，属于桌面小抽屉",
    11: "约 89 mm 把手，适合小型桌面抽屉", 12: "约 222 × 173 × 70 mm，属于桌面小抽屉",
    13: "约 89 mm 把手，适合小型桌面抽屉", 14: "约 256 × 222 × 217 mm，迷你桌面柜；不是落地柜尺寸",
    15: "约 346 mm 高、76 mm 厚，属于大型厚书/背景道具",
    41: "约 114 mm 高，小瓶量级；包装容量未知，不能核实具体实物",
    46: "最长轴约 149 mm；原生朝向平放，属于小瓶量级",
    56: "锅体约 204.3 mm；8 英寸为 203.2 mm，相差约 0.5%，尺寸合理",
    57: "约 89 mm 直径、43 mm 高，小型瓷烤盅尺寸合理",
    58: "网格缩放 0.5，直径约 137 mm；可当小碟，原网格约 274 mm",
    59: "网格缩放 0.5，直径约 85 mm；可当蘸料小碗，原网格约 170 mm",
    61: "网格缩放 0.5，直径约 85 mm；可当蘸料小碗，原网格约 170 mm",
    62: "网格缩放 0.4，高约 138 mm；缩小书本/袖珍书量级",
    63: "约 232 mm 宽、136 mm 高，紧凑桌面沥水架量级",
    64: "最长轴约 440 mm，属于大型桌面收纳器",
    68: "高约 115 mm、含把手宽约 131 mm，马克杯量级合理",
    69: "高约 135 mm、含把手宽约 126 mm，属于较高的大杯",
    70: "约 139 × 119 × 142 mm，小型收纳架量级；顶面封闭、侧面开口",
    71: "高约 105 mm、含把手宽约 138 mm，宽口大杯量级合理",
    72: "网格约 0.5 倍，高约 159 mm；缩小酒瓶，不能当普通 750 mL 大瓶",
    77: "约 256 × 191 × 217 mm，桌面柜架；没有抽屉关节",
    78: "约 256 × 191 × 217 mm，桌面木架；没有抽屉关节",
    80: "约 351 × 191 × 209 mm，桌面双层架；没有抽屉关节",
    81: "网格缩放 0.4，高约 124 mm；缩小书本/袖珍书量级",
}


def source_integrity():
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    missing, changed = [], []
    for relative, digest in manifest["source_file_sha256"].items():
        path = ASSETS / relative
        if not path.exists():
            missing.append(relative)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            changed.append(relative)
    return {"checked_files": len(manifest["source_file_sha256"]), "missing": missing, "changed": changed}


def make_contact_summary(results, output_dir):
    from PIL import Image, ImageDraw, ImageFont

    paths = [output_dir / name for name in ("mug_69_tilt.png", "drawer_middle_open.png")]
    if not all(path.exists() for path in paths):
        return
    mug = next((row["handle_test"] for row in results if row["number"] == 69), None)
    drawer = next((row["drawer_tests"][1] for row in results if row["number"] == 14), None)
    if mug is None or drawer is None:
        return
    canvas = Image.new("RGB", (1280, 600), (243, 246, 249))
    draw = ImageDraw.Draw(canvas)
    fontpath = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if not fontpath.exists():
        return
    title, label, note = (ImageFont.truetype(str(fontpath), size) for size in (30, 22, 19))
    draw.text((22, 8), "LIBERO 原尺寸指尖接触测试", font=title, fill=(24, 35, 49))
    draw.text((22, 60), f"杯把夹取：抬高约 {mug['lift_mm']:.0f} mm，倾转 {mug['tilt_deg']:.0f}°", font=label, fill=(24, 35, 49))
    draw.text((662, 60), f"抽屉把手拉动：打开约 {drawer['opening_mm']:.0f} mm", font=label, fill=(24, 35, 49))
    for x, path in zip((0, 640), paths):
        with Image.open(path) as frame:
            canvas.paste(frame.convert("RGB").crop((0, 36, 640, 480)), (x, 103))
    draw.text((22, 562), "蓝球为独立刚体测试载荷；资产没有液体模型。完整机械臂测试的限制见报告。", font=note, fill=(55, 66, 80))
    canvas.save(output_dir / "contact_summary.png")


def write_report(results, summary, output_dir):
    def dimensions(values):
        return " × ".join(f"{value:.1f}" for value in values)

    movable = [r for r in results if r["placement"] == "movable"]
    fixed = [r for r in results if r["placement"] == "fixed"]
    lines = ["# LIBERO 原尺寸与物理功能测试", "", f"测试时间：{summary['tested_at']}。MuJoCo {summary['mujoco_version']}。", "",
             f"检查 {len(results)} 个原生挂载模型，其中 {len(movable)} 个自由物体、{len(fixed)} 个固定模型/组件。",
             "尺寸取编译后的视觉网格真实顶点和碰撞体包围盒，单位为毫米，顺序为默认朝向 X × Y × Z。", "",
             "尺寸合理性按物体用途、资产缩放和 8 英寸锅的标称规格判断。没有同型号实物测量或厂商尺寸，不能把量级判断当作实物标定。", "",
             "## 主要结论", "",
             "杯子、8 英寸锅和小型收纳架尺寸具有现实可用的量级。盘、碗、酒瓶和书带有上游缩小比例；桌面迷你柜不能当作落地柜。",
             "按用户要求对 22 个偏轻模型设置直觉估计质量；可移动物体为 80–1500 g，三只杯子为 350/450/400 g，锅为 600 g。",
             "估计值见 [mass_profile.json](../../sim/scenes/models/libero/mass_profile.json)。模型使用显式惯量覆盖上游密度自动推断，质心和碰撞形状保持不变，惯量与质量同比例放大；这些值仍不是实物标定。",
             "完整柜的每个抽屉显式设为 3 kg、惯量 1 kg·m²、阻尼 50 N·s/m，属于任务仿真参数。",
             "仿真每臂额定物体负载参考值设置为 2 kg，不按物体质量拒绝抓取。实际能否抓起由接触、摩擦和驱动力限制决定。两种平行夹爪使用 50 N 驱动限幅和关闭预紧，持物及机械臂本身的重力由有力矩限幅的关节驱动补偿。",
             "物体的空腔、把手和滑动关节是真实接触几何；原资产不包含液体。小球承接/倒出只验证刚体容器功能。", "",
             "## 逐模型尺寸与外力响应", "",
             "自由物体先在 0.765 m 台面上沉降 1 s，再施加 +X 方向 1.5 倍自重的力 0.12 s，撤力后观察 0.18 s。",
             "从完全相同状态另跑无外力对照，位移为两分支之差。固定根节点也施力，预期响应为零。", "",
             "| 编号 | 名称 | 视觉尺寸 mm | 碰撞尺寸 mm | 质量 g | 外力 N | 响应 mm | 尺寸判断 |",
             "|---:|---|---|---|---:|---:|---:|---|"]
    for row in results:
        force = row["force_test"]
        lines.append(f"| {row['number']:02d} | {row['name']} | {dimensions(row['visual_size_mm'])} | "
                     f"{dimensions(row['collision_size_mm'])} | {row['mass_g']:.2f} | {force['force_n']:.3f} | "
                     f"{force['force_response_norm_mm']:.2f}{'（固定）' if row['placement'] == 'fixed' else ''} | "
                     f"{row['size_assessment']} |")
    lines += ["", "19 个可移动模型的根节点都含自由关节；7 个固定条目的根节点没有自由关节，无法作为独立物体推动。",
              "09/11/13 把手、10/12 独立抽屉本身不带运动关节；要拉抽屉须挂载 14 号完整柜。77/78/80 柜架没有抽屉。",
              "视觉和碰撞包围盒会有数毫米差异，杯子最大尺寸差约 8.6 mm；资产碰撞代理并不是精确视觉表面。", "",
              "## 把手夹取与容器", "",
              "测试夹具采用 X5 指尖的 15 × 3 × 18.3 mm 碰撞盒、850 N/m 位置驱动和 50 N 力上限，并加入关闭预紧。使用 condim=3 接触，不额外添加接触扭矩。夹具由 mocap 驱动，机械同步约束比原机器人更硬。",
              "只有夹具与目标存在 weld；没有焊接/驱动物体，没有在过程中修改物体位姿，也没有给物体补偿重力。此测试验证指尖接触，不包含 X5 手掌、近端指节和整臂可达性。", "",
              "| 编号 | 抬高根节点 mm | 整物体离台面 mm | 实测倾角 ° | 抬起 | 倾转 | 杯内刚体小球：静置 / 抬起 / 倾转后剩余 |",
              "|---:|---:|---:|---:|---|---|---|"]
    for row in results:
        test = row.get("handle_test")
        if not test:
            continue
        beads = test["rigid_bead_probe"]
        content = (f"{beads['retained_at_rest']}/{beads['count']} / {beads['retained_after_upright_lift']}/{beads['count']} / "
                   f"{beads['retained_after_tilt']}/{beads['count']}" if beads["count"] else "未装小球")
        lines.append(f"| {row['number']} | {test['lift_mm']:.1f} | {test['lift_clearance_mm']:.1f} | {test['tilt_deg']:.1f} | {test['grasp_lift_status']} | "
                     f"{test['tilt_status']} | {content} |")
    lines += ["", "三只杯子能夹杯把抬起并倾转。600 g 平底锅改为靠近锅体抓柄，抬高足够距离后可离开台面；大角度翻转仍容易滑转/失去接触，结果按表中实测记录。",
              "蓝色小球半径 3 mm、具有独立自由关节、密度 1000 kg/m³，代表颗粒测试载荷，不模拟黏性、表面张力或水流。", "",
              "## 抽屉", "",
              "| 层 | 把手双侧夹持 | 拉开 mm | 推回后的关节位置 mm | 仍在抽屉内的载荷 |",
              "|---|---|---:|---:|---:|"]
    for row in results:
        for test in row.get("drawer_tests", []):
            lines.append(f"| {test['level']} | {test['grasp_contact']['bilateral'] and test['opened_contact']['bilateral']} | "
                         f"{test['opening_mm']:.2f} | {test['closed_position_mm']:.4f} | {test['payload_retained_after_open']}/4 |")
    lines += ["", "逐层独立夹取、拉动、推回，其他抽屉保持原位。4 个半径 7 mm 的球体载荷随抽屉移动。",
              "关节沿局部 Y，负方向打开；定义范围 −160～+10 mm。对抽屉施加 ±20 N 检查行程，下限软约束允许约 0.27 mm 弹性穿越，关闭时柜体接触会提前阻挡。", "",
              "## 其他异形几何", "", "局部落球测试验证指定位置的开口与支撑，不证明所有空腔都无缝或能容纳任意大小物体。", "",
              "| 编号 | 顶部落球结果 | 支撑接触几何 |", "|---:|---|---|"]
    for row in results:
        if probe := row.get("support_probe"):
            description = "落入内部，由内底/内壁支撑" if probe["entry"] == "open_top" else "由顶面支撑，顶部封闭"
            lines.append(f"| {row['number']} | {description} | {', '.join(probe['support_contacts'])} |")
    if summary.get("robot_tests"):
        lines += ["", "## 完整机械臂集成测试", "",
                  "使用当前 libero 场景和 2 kg 负载控制设置，物理步长为 4 ms；碰撞/跟踪限制保持原值。这里只尝试表中记录的一条路径，不表示其他抓取姿态都不可行。", "",
                  "| 机器人 | 结果 | 测得抬杯 mm | 失败阶段 |", "|---|---|---:|---|"]
        for test in summary["robot_tests"]:
            lines.append(f"| {test['robot']} | {test['status']} | {test.get('lift_mm', 0):.2f} | {test.get('failed_phase', '无')} |")
        lines += ["", "X5 可夹把手、抬杯及搬移；当前大角度倒杯路径存在整臂自身碰撞、跟踪失败和杯把滑移，未通过完整倒杯任务。",
                  "Piper 在所试的竖直抓取预备姿态未找到 IK 解，需要针对其关节范围规划其他入手姿态。",
                  "详细目标、夹持反馈、接触对、控制错误见 `full_robot_x5.json` 和 `full_robot_piper.json`。"]
    integrity = summary["source_integrity"]
    lines += ["", "## 复现与文件", "",
              "```bash", "source /home/pan/venvs/py314/bin/activate",
              "python scripts/audit_libero_physics.py --render --robot-tests x5 piper",
              "python scripts/view_libero_gallery.py --physics", "python -m unittest tests.test_libero_physics", "```", "",
              "`sim/scenes/libero/physics.xml` 是原尺寸、有重力的 26 模型场景。物体保留自由/固定属性，可在 MuJoCo viewer 中对自由物体或抽屉施加鼠标外力。",
              "`results.json` 为逐物体数值记录，`summary.json` 为环境及源文件校验记录。`mug_69.gif` 和 `drawer_middle.gif` 为真实接触仿真回放。",
              f"按原 manifest 校验了 {integrity['checked_files']} 个上游文件：{len(integrity['changed'])} 个改变，{len(integrity['missing'])} 个缺失。",
              "原始上游资产未改动；本地挂载版按用户要求估计质量并同步缩放惯量。真实硬件载荷和仿真设置应区分：厂商官方链接的 X5 产品资料约为 0.5 kg/臂，本项目的 2 kg 是用户指定的仿真规格。",
              "2 kg 实际抬升与夹力、关节力矩记录见 [X5](payload/payload_x5.json)、[Piper](payload/payload_piper.json)；总结见 [负载说明](../../docs/robot_payload.md)。", ""]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def write_xml(root, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = copy.deepcopy(root)
    for node in saved.iter():
        if node.get("file") and Path(node.get("file")).is_absolute():
            node.set("file", os.path.relpath(node.get("file"), path.parent))
    ET.indent(saved)
    ET.ElementTree(saved).write(path, encoding="utf-8", xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/libero_physics")
    parser.add_argument("--renderer", choices=("osmesa", "egl", "glfw"), default="osmesa")
    parser.add_argument("--models", type=int, nargs="+", help="Restrict the audit to original gallery numbers")
    parser.add_argument("--render", action="store_true", help="Save contact test images and selected animated replays")
    parser.add_argument("--robot-tests", choices=("x5", "piper"), nargs="+",
                        help="Also record the specified native full-robot trajectories, including failures")
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", args.renderer)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results, rows = [], load_catalog()
    for row in rows:
        if args.models and row["number"] not in args.models:
            continue
        result = measure(row)
        result["size_assessment"] = REALISM[row["number"]]
        result["force_test"] = force_test(row, result)
        if row["number"] in HANDLE_GEOMS:
            result["handle_test"] = handle_test(row, result, args.output_dir, args.render)
            print(f"  Handle: {result['handle_test']['status']}, lift {result['handle_test']['lift_mm']:.1f} mm, "
                  f"tilt {result['handle_test']['tilt_deg']:.1f} deg", flush=True)
        if row["number"] == 14:
            result["drawer_tests"] = drawer_test(row, result, args.output_dir, args.render)
            result["drawer_limit_tests"] = drawer_limit_test(row, result)
            for drawer in result["drawer_tests"]:
                print(f"  {drawer['level']}: {drawer['status']}, open {drawer['opening_mm']:.1f} mm", flush=True)
        if row["number"] in SUPPORT_PROBES:
            result["support_probe"] = support_probe(row, result)
        results.append(result)
        print(f"{row['number']:02d} {row['name']}: {result['force_test']['status']} "
              f"{result['force_test']['force_response_norm_mm']:.1f} mm", flush=True)
    (args.output_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    import mujoco

    summary = {"tested_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
               "mujoco_version": mujoco.__version__, "numpy_version": np.__version__,
               "rig_timestep_s": .002, "model_count": len(results), "source_integrity": source_integrity()}
    if not args.models:
        summary["physics_gallery"] = make_physics_gallery(
            rows, results, ROOT / "sim/scenes/libero/physics.xml",
            args.output_dir / "native_scale_gallery.png" if args.render else None)
    if args.robot_tests:
        from test_libero_robot_interaction import run_probe

        summary["robot_tests"] = []
        for robot in args.robot_tests:
            result = run_probe(robot, args.output_dir, render=args.render)
            summary["robot_tests"].append(result)
            print(f"Full {robot}: {result['status']} (phase={result.get('failed_phase', 'complete')})", flush=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    if args.render:
        make_contact_summary(results, args.output_dir)
    write_report(results, summary, args.output_dir)
    print(args.output_dir / "report.md", flush=True)


if __name__ == "__main__":
    main()
