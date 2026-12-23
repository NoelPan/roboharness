"""Shared MuJoCo state, bounded PD references, and contact watchdog."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import mujoco
import numpy as np

from .config import CONTROL_DEFAULTS, strict_json
from .geometry import arm_indices, pose, quaternion_matrix, rotation_error
from .localization import register_instances
from .robots import load_scene


class ControlFault(RuntimeError):
    """A non-recoverable physical/control failure; never blindly retry."""


class JointTrackingError(ControlFault):
    def __init__(self, arm_name, error_rad):
        super().__init__(f"{arm_name or 'Arm'} joint tracking error too large: {error_rad:.3f} rad")
        self.arm_name = arm_name
        self.error_rad = float(error_rad)


class UserStop(RuntimeError):
    pass


class TaskTimeout(RuntimeError):
    pass


class Arm:
    """Joint, TCP, and grasp state for one arm in the shared simulation."""

    def __init__(self, sim, name):
        self.sim = sim
        self.model, self.data = sim.model, sim.data
        self.name = name
        self.tcp_site = self.model.site(f"{name}_tcp").id
        self.settings = sim.settings
        joint_names = tuple(f"{name}_joint{i}" for i in range(1, 7))
        jaw_name, base_name = f"{name}_gripper", f"{name}_base_link"
        self.finger_indices = arm_indices(self.model, (f"{name}_joint7", f"{name}_joint8"))[0]
        self.finger_directions = np.array([1, 1 if sim.robot == "x5" else -1])
        self.qi, self.vi, self.joints = arm_indices(self.model, joint_names)
        self.arm_actuators = np.array([sim._actuator_for(j) for j in self.joints])
        self.jaw_actuator = self.model.actuator(jaw_name).id
        self.arm_reference = self.data.qpos[self.qi].copy()
        self.arm_velocity = np.zeros_like(self.arm_reference)
        self.contact_instance = None
        self.held = None
        self.release_in_progress = None
        self.hold_missed_steps = 0
        self.slip_reported = False
        self.slipped_item = None
        self.kp = self.model.actuator_gainprm[self.arm_actuators, 0].copy()
        self.kv = -self.model.actuator_biasprm[self.arm_actuators, 2].copy()
        if np.any(self.kp <= 0) or any(self.model.actuator_biastype[a] != mujoco.mjtBias.mjBIAS_AFFINE for a in self.arm_actuators):
            raise ValueError("当前控制器要求机械臂使用位置 PD actuator")
        self.open_control = float(self.model.actuator_ctrlrange[self.jaw_actuator, 1])
        self.close_control = 0.0
        prefix = f"{name}_"
        self.pads = {side: {self.model.geom(f"{prefix}{side}_pad{i}").id for i in (1, 2)}
                     for side in ("left", "right")}
        self.pad_geoms = self.pads["left"] | self.pads["right"]
        self.measure_pads = [self.model.geom(f"{prefix}{side}_pad1").id
                             for side in ("left", "right")]
        base = self.model.body(base_name).id
        self.base_body = base
        robot_bodies = {base}
        for body in range(base + 1, self.model.nbody):
            if self.model.body_parentid[body] in robot_bodies:
                robot_bodies.add(body)
        self.robot_bodies = frozenset(robot_bodies)
        self.robot_geoms = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in robot_bodies}
        self.jaw_reference = float(self.data.ctrl[self.jaw_actuator])
        self.min_opening_m, self.max_opening_m = 0.0, 2 * self.open_control
        if sim.robot == "x5":
            # The physical X5 fingertips leave a small gap with both slides at zero.
            self.min_opening_m = self.jaw_opening() - 2 * self.jaw_reference
            self.max_opening_m += self.min_opening_m
        self.requested_opening_m = self.min_opening_m + 2 * self.jaw_reference
        self.active = False
        self.jaw_closing = False
        self.hold_force_requested = False
        self.payload_jacobian = np.zeros((3, self.model.nv))

    @property
    def max_payload_kg(self):
        """Nominal payload metadata; motion is governed by actuator/contact limits."""
        return float(self.settings.get("max_payload_kg", CONTROL_DEFAULTS["max_payload_kg"]))

    def payload_gravity_torque(self):
        """Compensate carried weight through the actual arm actuators, not the object."""
        if self.held is None or not self.settings.get("payload_gravity_compensation", True):
            return np.zeros(len(self.vi))
        item = self.held[0]
        mass = float(self.model.body_subtreemass[item.body])
        holders = sum(arm.held is not None and arm.held[0].body == item.body for arm in self.sim.arms.values())
        parent = int(self.model.site_bodyid[self.tcp_site])
        mujoco.mj_jac(self.model, self.data, self.payload_jacobian, None, self.data.subtree_com[item.body], parent)
        return self.payload_jacobian[:, self.vi].T @ (-self.model.opt.gravity * mass / max(holders, 1))

    @property
    def tcp(self):
        return self.data.site(self.tcp_site).xpos.copy()

    @property
    def tcp_rotation(self):
        return self.data.site(self.tcp_site).xmat.reshape(3, 3).copy()

    def approach_axis(self):
        site = self.model.site(self.tcp_site)
        direction = quaternion_matrix(site.quat).T @ site.pos
        return direction / np.linalg.norm(direction)

    def read_state(self):
        self.sim.assert_owner()
        return {"tcp": pose(self.tcp, self.tcp_rotation), "joint_angles_rad": self.data.qpos[self.qi].tolist(),
                "opening_m": self.jaw_opening(), "drive_target_opening_m": self.requested_opening_m,
                "pad_feedback": self.pad_feedback(), "held_object_id": self.held[0].id if self.held else None,
                "held_mass_kg": float(self.model.body_subtreemass[self.held[0].body]) if self.held else 0.0}

    def capabilities(self):
        left, right = self.measure_pads
        rotation = self.tcp_rotation
        approach_tcp = self.approach_axis()
        approach_world = rotation @ approach_tcp
        offset = self.data.geom_xpos[[left, right]] - self.tcp
        closing = rotation.T @ (offset[1] - offset[0])
        closing /= np.linalg.norm(closing)
        closing_world = rotation @ closing
        lateral_world = np.cross(approach_world, closing_world)
        lateral_norm = float(np.linalg.norm(lateral_world))
        if lateral_norm > 1e-9:
            lateral_world /= lateral_norm

        def half_extent(geom_id, axis_world):
            rmat = self.data.geom_xmat[geom_id].reshape(3, 3)
            return float(np.abs(axis_world @ rmat) @ self.model.geom_size[geom_id])

        fingertip_offset = max(
            float((self.data.geom_xpos[g] - self.tcp) @ approach_world) + half_extent(g, approach_world)
            for g in self.pad_geoms
        )
        pad_length = float(np.mean([2.0 * half_extent(g, approach_world) for g in self.measure_pads]))
        pad_width = float(np.mean([2.0 * half_extent(g, lateral_world) for g in self.measure_pads]))
        pad_thickness = float(np.mean([2.0 * half_extent(g, closing_world) for g in self.measure_pads]))
        outer_thicknesses = []
        for side, outward in (("left", -closing_world), ("right", closing_world)):
            tip_geom = left if side == "left" else right
            inner_face = float((self.data.geom_xpos[tip_geom] - self.tcp) @ outward) - half_extent(tip_geom, outward)
            outer_face = max(
                float((self.data.geom_xpos[g] - self.tcp) @ outward) + half_extent(g, outward)
                for g in self.pads[side]
            )
            outer_thicknesses.append(max(0.0, outer_face - inner_face))
        finger_outer_thickness = float(np.mean(outer_thicknesses))

        site = self.model.site(self.tcp_site)
        parent = int(self.model.site_bodyid[site.id])
        return {"tcp_origin": "MuJoCo tcp site",
                "tcp_parent_body": self.model.body(parent).name,
                "tcp_origin_in_parent_m": site.pos.tolist(),
                "base_position_m": self.data.xpos[self.base_body].tolist(),
                "pad_centers_in_tcp_m": (offset @ rotation).tolist(),
                "closing_axis_tcp": closing.round(6).tolist(),
                "approach_axis_tcp": approach_tcp.round(6).tolist(),
                "fingertip_offset_along_approach_m": fingertip_offset,
                "pad_length_m": pad_length,
                "pad_width_m": pad_width,
                "pad_thickness_m": pad_thickness,
                "finger_outer_thickness_m": finger_outer_thickness,
                "workspace_min_m": self.settings["workspace_min_m"],
                "workspace_max_m": self.settings["workspace_max_m"],
                "opening_range_m": [self.min_opening_m, self.max_opening_m],
                "max_payload_kg": self.max_payload_kg,
                "initial_state": self.read_state()}

    def jaw_opening(self):
        left, right = self.measure_pads
        centers = self.data.geom_xpos
        axis = centers[right] - centers[left]
        distance = np.linalg.norm(axis)
        if distance < 1e-9:
            return 0.0
        axis /= distance
        thickness = sum(np.abs(axis @ self.data.geom_xmat[g].reshape(3, 3)) @ self.model.geom_size[g]
                        for g in self.measure_pads)
        return max(0.0, float(distance - thickness))

    def jaw_control(self, opening_m):
        fraction = (opening_m - self.min_opening_m) / (self.max_opening_m - self.min_opening_m)
        return float(self.close_control + fraction * (self.open_control - self.close_control))

    def pad_feedback(self):
        forces = {"left": 0.0, "right": 0.0}
        touched = {"left": set(), "right": set()}
        wrench = np.empty(6)
        for index, contact in enumerate(self.data.contact):
            first, second = contact.geom
            for side, pads in self.pads.items():
                other = second if first in pads else first if second in pads else None
                if other is None or other in self.sim.robot_geoms:
                    continue
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                force = max(0.0, float(wrench[0]))
                forces[side] += force
                if force > 0.05:
                    instance = self.sim.geom_instances.get(other)
                    touched[side].add(instance.id if instance else "unknown")
        shared = (touched["left"] & touched["right"]) - {"unknown"}
        if len(shared) == 1:
            status = "bilateral_contact"
        elif bool(touched["left"]) != bool(touched["right"]) and "unknown" not in touched["left"] | touched["right"]:
            status = "one_sided_contact"
        elif touched["left"] or touched["right"]:
            status = "unknown"
        else:
            status = "no_contact"
        return {"forces_n": forces, "contacts": {side: sorted(ids) for side, ids in touched.items()},
                "status": status, "bilateral_object_id": next(iter(shared)) if len(shared) == 1 else None}

    def update_hold(self, feedback):
        if self.held is not None or self.release_in_progress is not None:
            return
        item = self.sim.instances.get(feedback["bilateral_object_id"])
        if item is not None and item.free_address is not None:
            rotation = self.tcp_rotation
            self.hold_missed_steps = 0
            self.slip_reported = False
            self.slipped_item = None
            self.held = (item, rotation.T @ (self.data.xpos[item.body] - self.tcp),
                         rotation.T @ self.data.xmat[item.body].reshape(3, 3))

    def pads_touch(self, item):
        return any((a in self.pad_geoms and b in item.geoms) or
                   (b in self.pad_geoms and a in item.geoms)
                   for a, b in (contact.geom for contact in self.data.contact))

    def check_held(self, feedback):
        item, translation, rotation = self.held
        actual = self.data.xpos[item.body]
        tcp_rotation = self.tcp_rotation
        displacement = np.linalg.norm(actual - (self.tcp + tcp_rotation @ translation))
        angle = np.linalg.norm(rotation_error(tcp_rotation @ rotation, self.data.xmat[item.body].reshape(3, 3)))
        # Contact force can be distributed over several points below the
        # per-point feedback threshold even while the pads still hold the item.
        touched = self.pads_touch(item)
        self.hold_missed_steps = 0 if touched else self.hold_missed_steps + 1
        if self.jaw_closing and feedback["bilateral_object_id"] == item.id:
            # Closing fingers can center a free object before the grip settles.
            # Track the settled grasp transform, while still checking loss of contact.
            self.held = (item, tcp_rotation.T @ (actual - self.tcp),
                         tcp_rotation.T @ self.data.xmat[item.body].reshape(3, 3))
            return
        if self.release_in_progress is not None:
            if not touched and self.jaw_opening() > self.release_in_progress + 0.0005:
                self.held = None
            return
        lost_contact = self.hold_missed_steps * self.model.opt.timestep > 0.06
        if displacement > 0.012 or angle > 0.22 or lost_contact:
            if feedback["bilateral_object_id"] != item.id or lost_contact:
                # The remaining pad may brush the cube as the gripper withdraws.
                self.slipped_item = item if touched else None
                self.held = None
                self.report_grasp_issue(item, "object_dropped", "Object dropped; re-observe, re-locate, and re-attempt the grasp")
            else:
                self.held = (item, tcp_rotation.T @ (actual - self.tcp),
                             tcp_rotation.T @ self.data.xmat[item.body].reshape(3, 3))
                if not self.slip_reported:
                    self.report_grasp_issue(item, "grasp_slipped", "Held object slipped; verify the grasp and object position")
                    self.slip_reported = True

    def report_grasp_issue(self, item, code, message):
        entry = {"code": code, "object_id": item.id, "message": message}
        if self.name:
            entry["arm"] = self.name
        self.sim.grasp_warnings.append(entry)


class Simulation:
    def __init__(self, scene, control, events, *, viewer=False, realtime=False,
                 stop_file=None, deadline=None, robot=None, stop_requested=None):
        self.owner = threading.get_ident()
        self.settings = control
        self.events = events
        self.scene_path = Path(scene)
        self.model = load_scene(scene, robot)
        if not all(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint1") >= 0
                   for name in ("left", "right")):
            raise ValueError("场景需要受支持的机械臂：双臂 ARX X5 或双臂 Piper")
        # X5's second finger opens with positive travel, Piper's with negative travel.
        self.robot = "x5" if self.model.joint("left_joint8").range[0] == 0 else "piper"
        self.settings = dict(self.settings)
        min_z = 0.770 if self.robot == "x5" else 0.780
        for key, bounds in (("workspace_min_m", [-0.55, -0.03, min_z]),
                            ("workspace_max_m", [0.55, 0.67, 1.25])):
            if np.array_equal(self.settings[key], CONTROL_DEFAULTS[key]):
                self.settings[key] = bounds
        self.cameras = tuple(camera.name for i in range(self.model.ncam)
                             if (camera := self.model.camera(i)).name)
        if not self.cameras:
            raise ValueError("场景至少需要一台有名称的 MuJoCo 摄像头")
        self.default_camera = next((name for name in ("table_edge", "cam_head", "overview") if name in self.cameras),
                                   self.cameras[0])
        self.data = mujoco.MjData(self.model)
        self.viewer = None
        self.viewer_data = None
        self.viewer_threads = []
        self.realtime = realtime or viewer
        self.stop_file = Path(stop_file) if stop_file else None
        self.stop_requested = stop_requested
        self.deadline = deadline
        self.stage = "initializing"
        self.step_count = 0
        self.contact_steps = 0
        self.max_tracking_error_rad = 0.0
        self.forbidden_contacts = []
        self.grasp_warnings = []
        self._debug_markers: list[dict] = []
        self.last_viewer_sync = 0.0
        self.next_tick = time.monotonic()
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        mujoco.mj_forward(self.model, self.data)
        self.arms = {name: Arm(self, name) for name in ("left", "right")}
        self.robot_geoms = set().union(*(arm.robot_geoms for arm in self.arms.values()))
        # Account for arm weight through the force-limited actuators. Built-in
        # body gravity compensation would provide support outside those limits.
        robot_bodies = set().union(*(arm.robot_bodies for arm in self.arms.values()))
        self.model.body_gravcomp[list(robot_bodies)] = 0
        mujoco.mj_forward(self.model, self.data)
        self.instances = register_instances(self.model)
        self.geom_instances = {geom: item for item in self.instances.values() for geom in item.geoms}
        if viewer:
            from mujoco import viewer as mj_viewer
            previous_threads = set(threading.enumerate())
            # Native viewer controls write only to a display copy. They never
            # modify the live simulation state.
            self.viewer_data = mujoco.MjData(self.model)
            mujoco.mj_copyData(self.viewer_data, self.model, self.data)
            self.viewer = mj_viewer.launch_passive(self.model, self.viewer_data,
                                                       show_left_ui=False, show_right_ui=False)
            self.viewer_threads = [t for t in threading.enumerate() if t not in previous_threads]
            self.viewer.cam.lookat[:] = [0, 0.50, 0.88]
            self.viewer.cam.distance = 1.7
            self.viewer.cam.azimuth = 135
            self.viewer.cam.elevation = -40
            self.sync_viewer()

    def begin_task(self, deadline):
        """Start task accounting without resetting the scene or joint state."""
        self.assert_owner()
        self.deadline = deadline
        self.stage = "initializing"
        self.step_count = 0
        self.contact_steps = 0
        self.max_tracking_error_rad = 0.0
        self.forbidden_contacts = []
        self.grasp_warnings.clear()
        self.clear_debug_markers()
        for arm in self.arms.values():
            arm.contact_instance = None

    @staticmethod
    def _truncate_label(text: str, max_bytes: int = 64) -> str:
        raw = str(text or "").encode("utf-8")
        if len(raw) <= max_bytes:
            return raw.decode("utf-8")
        return raw[:max_bytes].decode("utf-8", errors="ignore")

    def set_debug_markers(self, markers: list[dict]):
        """Set 3D debug markers (e.g. measure points/vectors) to render in the MuJoCo passive viewer."""
        self.assert_owner()
        cleaned = []
        for item in markers:
            entry: dict = {
                "pos": [float(v) for v in item["pos"]],
                "label": self._truncate_label(item.get("label", "")),
                "rgba": [float(c) for c in item.get("rgba", (1.0, 0.23, 0.19, 0.92))],
            }
            if item.get("to_pos") is not None:
                entry["to_pos"] = [float(v) for v in item["to_pos"]]
            cleaned.append(entry)
        self._debug_markers = cleaned
        self.sync_viewer()

    def clear_debug_markers(self):
        self.assert_owner()
        if self._debug_markers:
            self._debug_markers = []
            self.sync_viewer()

    def _render_debug_markers_locked(self):
        scn = getattr(self.viewer, "user_scn", None)
        if scn is None:
            return
        scn.ngeom = 0
        if not self._debug_markers:
            return
        eye = np.eye(3, dtype=np.float64).ravel()
        sphere_size = np.array([0.008, 0.0, 0.0], dtype=np.float64)
        end_sphere_size = np.array([0.006, 0.0, 0.0], dtype=np.float64)
        zero3 = np.zeros(3, dtype=np.float64)
        for item in self._debug_markers:
            pos = np.asarray(item["pos"], dtype=np.float64)
            rgba = np.asarray(item["rgba"], dtype=np.float32)
            if "to_pos" in item:
                to_pos = np.asarray(item["to_pos"], dtype=np.float64)
                has_arrow = float(np.linalg.norm(to_pos - pos)) > 1e-6
                needed = 3 if has_arrow else 1
                if scn.ngeom + needed > scn.maxgeom:
                    break
                start_geom = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(start_geom, mujoco.mjtGeom.mjGEOM_SPHERE, sphere_size, pos, eye, rgba)
                start_geom.label = item["label"]
                scn.ngeom += 1
                if has_arrow:
                    end_geom = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(end_geom, mujoco.mjtGeom.mjGEOM_SPHERE, end_sphere_size, to_pos, eye, rgba)
                    end_geom.label = ""
                    scn.ngeom += 1
                    arrow_geom = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(arrow_geom, mujoco.mjtGeom.mjGEOM_ARROW, zero3, zero3, eye, rgba)
                    mujoco.mjv_connector(arrow_geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.003, pos, to_pos)
                    arrow_geom.label = ""
                    scn.ngeom += 1
                continue
            if scn.ngeom + 2 > scn.maxgeom:
                break
            # Highlight sphere + label right at the measured 3D point
            sphere = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(sphere, mujoco.mjtGeom.mjGEOM_SPHERE, sphere_size, pos, eye, rgba)
            sphere.label = item["label"]
            scn.ngeom += 1
            # Vertical pin stem so surface/bowl points remain clearly visible from oblique angles
            pin = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(pin, mujoco.mjtGeom.mjGEOM_CAPSULE, zero3, zero3, eye, rgba)
            mujoco.mjv_connector(
                pin,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                0.0018,
                pos,
                pos + np.array([0.0, 0.0, 0.045], dtype=np.float64),
            )
            pin.label = ""
            scn.ngeom += 1

    def sync_viewer(self):
        self.assert_owner()
        if self.viewer and self.viewer.is_running():
            with self.viewer.lock():
                self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = False
                if self.viewer_data is not None:
                    mujoco.mj_copyData(self.viewer_data, self.model, self.data)
                self._render_debug_markers_locked()
            self.viewer.sync()
            with self.viewer.lock():
                self.viewer.perturb.active = self.viewer.perturb.active2 = 0

    def _actuator_for(self, joint):
        ids = np.flatnonzero((self.model.actuator_trnid[:, 0] == joint) &
                            (self.model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT))
        if len(ids) != 1:
            raise ValueError("每个受控关节必须恰好对应一个 actuator")
        return ids[0]

    def assert_owner(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError("只有控制线程可读写在线 MjData")

    def check_abort(self):
        if self.stop_requested is not None and self.stop_requested():
            raise UserStop("Interrupted")
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TaskTimeout("任务超过总墙钟期限")
        if self.stop_file and self.stop_file.exists():
            raise UserStop("检测到停止文件")
        if self.viewer and not self.viewer.is_running():
            raise UserStop("观察窗口已关闭")

    @property
    def dual_arm(self):
        return "left" in self.arms

    @property
    def held(self):
        return next((arm.held for arm in self.arms.values() if arm.held), None)

    def read_state(self):
        self.assert_owner()
        if self.dual_arm:
            return {"arms": {name: arm.read_state() for name, arm in self.arms.items()}}
        return self.arms[None].read_state()

    def forward(self):
        self.assert_owner()
        mujoco.mj_forward(self.model, self.data)

    def capabilities(self):
        device = {"robot": self.robot, "frame": "world", "units": "m",
                  "cameras": list(self.cameras), "default_camera": self.default_camera}
        if self.dual_arm:
            table = self.model.geom("table_top")
            return {**device, "table_top_z_m": float(table.pos[2] + table.size[2]),
                    "arms": {name: arm.capabilities() for name, arm in self.arms.items()},
                    "camera_parameters": {name: self.camera_parameters(name) for name in self.cameras}}
        return {**device, **self.arms[None].capabilities()}

    def camera_parameters(self, name):
        model, data = self.model, self.data
        camera = model.camera(name).id
        parent_id = int(model.cam_bodyid[camera])
        parent_name = model.body(parent_id).name
        cam_rot = data.cam_xmat[camera].reshape(3, 3)
        img_right_world = cam_rot[:, 0]
        img_down_world = -cam_rot[:, 1]
        view_forward_world = -cam_rot[:, 2]
        params = {
            "parent_body": parent_name,
            "initial_pose_world": pose(data.cam_xpos[camera], cam_rot),
            "vertical_fov_deg": float(model.cam_fovy[camera]),
            "native_resolution_px": model.cam_resolution[camera].tolist(),
            "sensor_size_m": model.cam_sensorsize[camera].tolist(),
            "focal_length_m": model.cam_intrinsic[camera, :2].tolist(),
        }
        owner_arm = next((arm for arm in self.arms.values() if parent_id in arm.robot_bodies), None)
        if parent_name == "world":
            params["image_right_dir"] = img_right_world.tolist()
            params["image_down_dir"] = img_down_world.tolist()
            params["view_forward_dir"] = view_forward_world.tolist()
        elif owner_arm is not None:
            tcp_rot = owner_arm.tcp_rotation
            if owner_arm.name:
                params["arm"] = owner_arm.name
            params["image_right_tcp"] = (tcp_rot.T @ img_right_world).tolist()
            params["image_down_tcp"] = (tcp_rot.T @ img_down_world).tolist()
            params["view_forward_tcp"] = (tcp_rot.T @ view_forward_world).tolist()
        return params

    def scene_prompt(self):
        path = self.scene_path.with_suffix(".prompt.json")
        try:
            content = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            notes = {}
        else:
            try:
                notes = strict_json(content)
                if not isinstance(notes, dict) or not isinstance(notes.get("additional_info", ""), str):
                    raise ValueError("additional_info 必须为字符串")
            except ValueError as exc:
                raise ValueError(f"场景提示词配置无效（{path}）· {exc}") from exc
        return {
            "name": self.scene_path.stem,
            "robot": self.robot,
            "arm_dofs": {name or "main": len(arm.joints) for name, arm in self.arms.items()},
            "main_camera": self.default_camera,
            "wrist_cameras": [name for name in self.cameras if name == "wrist" or name.endswith("_wrist")],
            "additional_info": notes.get("additional_info", "").strip(),
        }

    def inter_arm_collisions(self, data):
        if not self.dual_arm:
            return []
        left = self.arms["left"].robot_geoms
        right = self.arms["right"].robot_geoms
        result = []
        for contact in data.contact:
            if contact.dist >= -self.settings["collision_penetration_m"]:
                continue
            a, b = contact.geom
            if not ((a in left and b in right) or (a in right and b in left)):
                continue
            names = [self.model.geom(g).name or f"geom-{g}" for g in (a, b)]
            result.append({"geoms": names, "penetration_m": round(float(-contact.dist), 6)})
        return result

    def step(self, *, paced=False, ignore_abort=False):
        self.assert_owner()
        if not ignore_abort:
            self.check_abort()
        # Refresh contact feedback before applying a force preload. In
        # particular, a dropped object must not leave one tick of stale clamp.
        mujoco.mj_forward(self.model, self.data)
        for arm in self.arms.values():
            actuators = arm.arm_actuators
            gravity = self.data.qfrc_bias[arm.vi] - self.data.qfrc_gravcomp[arm.vi] + arm.payload_gravity_torque()
            self.data.ctrl[actuators] = np.clip(
                arm.arm_reference + (gravity + arm.kv * arm.arm_velocity) / arm.kp,
                self.model.actuator_ctrlrange[actuators, 0], self.model.actuator_ctrlrange[actuators, 1])
            jaw_command = arm.jaw_reference
            if (arm.name and arm.hold_force_requested and arm.release_in_progress is None
                    and arm.requested_opening_m < arm.jaw_opening() - .001
                    and arm.pad_feedback()["status"] == "bilateral_contact"):
                # A blocked position target alone produced almost no clamp force
                # on thin handles. Apply the configured actuator force limit as
                # a closure preload; joint limits and contact still stop motion.
                joint = int(self.model.actuator_trnid[arm.jaw_actuator, 0])
                jaw_position = float(self.data.qpos[self.model.jnt_qposadr[joint]])
                jaw_command = jaw_position + self.model.actuator_forcerange[arm.jaw_actuator, 0] / self.model.actuator_gainprm[arm.jaw_actuator, 0]
            self.data.ctrl[arm.jaw_actuator] = np.clip(jaw_command, *self.model.actuator_ctrlrange[arm.jaw_actuator])
        mujoco.mj_step(self.model, self.data)
        self.step_count += 1
        if not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)) or np.any(self.data.warning.number):
            raise ControlFault("物理状态非有限或 MuJoCo 发出 warning")
        tracking_fault = None
        for arm in self.arms.values():
            tracking = float(np.max(np.abs(self.data.qpos[arm.qi] - arm.arm_reference)))
            self.max_tracking_error_rad = max(self.max_tracking_error_rad, tracking)
            if tracking_fault is None and tracking > self.settings["max_joint_tracking_error_rad"]:
                tracking_fault = JointTrackingError(arm.name, tracking)
        new_grasps = []
        for arm in self.arms.values():
            if arm.active or arm.held or arm.slipped_item:
                feedback = arm.pad_feedback()
                if arm.slipped_item and not arm.pads_touch(arm.slipped_item):
                    arm.slipped_item = None
                if feedback["status"] == "bilateral_contact":
                    self.contact_steps += 1
                if arm.held:
                    arm.check_held(feedback)
                elif arm.active:
                    new_grasps.append((arm, feedback))
        collisions = self.inter_arm_collisions(self.data)
        if collisions:
            self.forbidden_contacts.extend(collisions)
            self.events.emit("collision", stage=self.stage, contacts=collisions)
            first = collisions[0]
            pair = " / ".join(first["geoms"])
            depth_mm = first["penetration_m"] * 1000
            raise ControlFault(f"检测到双臂碰撞（{pair}，穿入 {depth_mm:.2f} mm），已停止轨迹")
        for arm, feedback in new_grasps:
            arm.update_hold(feedback)
        # A collision takes precedence over a tracking error on the same step.
        if tracking_fault is not None:
            raise tracking_fault
        if self.viewer and self.data.time - self.last_viewer_sync >= 1 / 50:
            self.sync_viewer()
            self.last_viewer_sync = self.data.time
        if self.realtime or paced:
            now = time.monotonic()
            self.next_tick = max(self.next_tick, now - 0.01) + self.model.opt.timestep
            time.sleep(max(0, self.next_tick - now))

    def hold(self, seconds, *, paced=False):
        for arm in self.arms.values():
            arm.arm_velocity[:] = 0
        for _ in range(max(1, round(seconds / self.model.opt.timestep))):
            self.step(paced=paced)

    def hold_position(self):
        for arm in self.arms.values():
            arm.arm_reference[:] = self.data.qpos[arm.qi]
            arm.arm_velocity[:] = 0

    def emergency_hold(self):
        """Revoke motion, retain jaw reference, and damp to the current posture."""
        self.hold_position()
        self.stage = "stopped"
        try:
            for _ in range(round(0.2 / self.model.opt.timestep)):
                self.step(ignore_abort=True)
        except ControlFault:
            pass

    def close(self):
        if self.viewer:
            self.viewer.close()
            # launch_passive.close() signals the GUI daemon but does not join
            # it. Exiting Python while it still destroys GL resources races
            # glfw.terminate() and can segfault. Retain the model/data until
            # the threads created by the viewer have completed.
            for thread in self.viewer_threads:
                thread.join(timeout=5.0)
                if thread.is_alive():
                    self.events.emit("viewer_shutdown_timeout", thread=thread.name)
