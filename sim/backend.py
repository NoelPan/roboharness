"""Self-contained MuJoCo robot backend owned by `sim/`."""

from __future__ import annotations

from collections import OrderedDict
import math
import os
from pathlib import Path
import random
import re
import time

import numpy as np

from bridge.protocol import (
    ActionCommand,
    BridgeControlFault,
    BridgeTaskTimeout,
    BridgeToolError,
    BridgeUnknownExecution,
    BridgeUserStop,
    MILLIMETER_DECIMALS,
    POSITION_DECIMALS,
    SELECTION,
    ToolResult,
    compact_state,
    error_payload,
    round_positions,
    validate,
)

from .config import SIM_CONFIG_PATH, default_sim_config, load_sim_config, validate_sim_config


NON_CATEGORY_QUERY = re.compile(
    r"[、，,。！？!?；;：:\n\r&|]|(?:以及|或者|并且|所有|全部|每个|任意一个|的位置|的尺寸|的朝向)"
    r"|^(?:请|找到|找出|定位一下|查询|返回|列出|选择|较[大小]|[一二两三四五六七八九十0-9]+[个只块件种])"
    r"|(?:方块|盒子|容器|物体)(?:和|与|或|及)"
    r"|(?:左边|右边|旁边|左侧|右侧|里面|中间)的"
    r"|\b(?:and|or|all|every|both|locate|find|return)\b",
    re.IGNORECASE,
)
LOCATE_QUERY_ERROR = (
    "query must be a short noun phrase for a single object category (e.g. 'red cup' or 'white box'); "
    "do not include multiple objects, counts, spatial modifiers, attribute requests, or action verbs."
)


class _NullEvents:
    def emit(self, _event, **_fields):
        pass

    def warn(self, _code, _message):
        pass


def _inward_range(bounds: list[float], decimals: int = POSITION_DECIMALS) -> list[float]:
    scale = 10 ** decimals
    lo = math.ceil(bounds[0] * scale - 1e-12) / scale
    hi = math.floor(bounds[1] * scale + 1e-12) / scale
    return [lo, hi] if lo <= hi else [round(bounds[0], decimals), round(bounds[1], decimals)]


def _pose_drift_metrics(before: dict, after: dict, *, euler_matrix, rotation_error) -> tuple[float, float]:
    displacement = float(np.linalg.norm(np.asarray(before["position_m"]) - after["position_m"]))
    angle = float(np.linalg.norm(rotation_error(euler_matrix(before["euler_deg"]), euler_matrix(after["euler_deg"]))))
    return displacement, angle


def _pose_drift(before: dict, after: dict, limit: float, *, euler_matrix, rotation_error) -> bool:
    displacement, angle = _pose_drift_metrics(before, after, euler_matrix=euler_matrix, rotation_error=rotation_error)
    return displacement > limit or angle > math.radians(5)


def _move_feedback(arm, start, target, rotation, plan, status, *, axis_rotation, pose, rotation_error,
                   arrive_position_m, arrive_rotation_deg) -> dict:
    position_error = float(np.linalg.norm(arm.tcp - target))
    request_error = math.degrees(float(np.linalg.norm(rotation_error(rotation, arm.tcp_rotation))))
    result = {
        "start": pose(*start),
        "target": pose(target, rotation),
        "position_error_m": position_error,
        "rotation_error_deg": request_error,
    }
    if plan is None:
        return result
    orientation_error = math.degrees(float(np.linalg.norm(rotation_error(plan.rotation, arm.tcp_rotation))))
    accepted_rotation = rotation @ axis_rotation(arm.approach_axis(), math.pi) if plan.half_turn else rotation
    target_error = math.degrees(float(np.linalg.norm(rotation_error(accepted_rotation, arm.tcp_rotation))))
    result.update(
        planned=pose(plan.position, plan.rotation),
        path=plan.path,
        rotation_error_deg=target_error,
        orientation_error_deg=orientation_error,
        reached=(status == "ok" and position_error <= arrive_position_m and target_error <= arrive_rotation_deg),
    )
    if status == "ok" and target_error > arrive_rotation_deg:
        result.update(
            status="error",
            code="orientation_not_reached",
            recoverable=True,
            message=f"TCP orientation differs from target by {target_error:.1f} deg; adjust from the measured pose",
        )
    notes = []
    if plan.approximate:
        result["approximate"] = True
        planned_distance = float(np.linalg.norm(plan.position - target))
        planned_angle = math.degrees(float(np.linalg.norm(rotation_error(plan.rotation, accepted_rotation))))
        notes.append(f"Used approximate pose (offset {planned_distance * 1000:.{MILLIMETER_DECIMALS}f} mm / {planned_angle:.1f} deg)")
    if plan.half_turn:
        notes.append("Empty gripper rotated 180 deg around approach axis, swapping finger directions")
    if notes:
        result["note"] = ". ".join(notes)
    return result


_DEBUG_MARKER_PALETTE = (
    (1.0, 0.23, 0.19, 0.92),
    (0.0, 0.90, 1.0, 0.92),
    (1.0, 0.84, 0.04, 0.92),
    (0.20, 0.78, 0.35, 0.92),
    (1.0, 0.18, 0.33, 0.92),
    (0.69, 0.32, 0.87, 0.92),
    (0.35, 0.78, 0.98, 0.92),
    (0.66, 1.0, 0.0, 0.92),
)


class MuJoCoBackend:
    """Self-contained MuJoCo simulation backend owning its own config, perception, locator, motion, and eval."""

    supports_get_info = True
    supports_locate = True
    supports_measure = True
    supports_wait = True
    supports_evaluation = True

    def __init__(
        self,
        sim_config: dict | str | Path | None = None,
        *,
        events=None,
        demo: bool = False,
        stop_file=None,
        stop_requested=None,
        locator=None,
        simulation=None,
        debug: bool = False,
    ):
        if isinstance(sim_config, dict):
            self.config = validate_sim_config(sim_config, require_locator_auth=not demo and locator is None)
        else:
            config_path = Path(sim_config) if sim_config is not None else SIM_CONFIG_PATH
            if config_path.is_file():
                self.config = load_sim_config(config_path, require_locator_auth=not demo and locator is None)
            elif demo or locator is not None or simulation is not None:
                self.config = validate_sim_config(default_sim_config(), require_locator_auth=False)
            else:
                raise ValueError(f"MuJoCo 后端配置文件不存在：{config_path}（可从 sim/config.example.json 复制）")

        self.events = events if events is not None else _NullEvents()
        self.demo = demo
        self.debug = bool(debug)
        self.secrets = tuple(
            s for s in ((self.config.get("locator_provider") or {}).get("api_key", ""),) if s
        )

        viewer = bool(self.config.get("viewer", False))
        realtime = bool(self.config.get("realtime", False))
        renderer = self.config.get("renderer")
        if simulation is None:
            os.environ["MUJOCO_GL"] = renderer or ("glfw" if viewer else "osmesa")

        import mujoco
        from .evaluation import capture_state, evaluate, expected_placements
        from .geometry import axis_rotation, euler_matrix, pose, rotation_error
        from .localization import instance_pose, resolve, sample_geometry_error
        from .locator import DemoLocator, LocatorClient, LocatorError
        from .motion import (
            ARRIVE_POSITION_M,
            ARRIVE_ROTATION_DEG,
            OPEN_FOR_HALF_TURN,
            Motion,
            MotionError,
            check_workspace,
            execute_group,
        )
        from .perception import Observer, mark_points, measure_normalized_point, measure_vector_3d, unpack
        from .robots import SCENES
        from .simulation import ControlFault, Simulation, TaskTimeout, UserStop

        self._mujoco = mujoco
        self._capture_state = capture_state
        self._evaluate = evaluate
        self._expected_placements = expected_placements
        self._axis_rotation = axis_rotation
        self._euler_matrix = euler_matrix
        self._pose = pose
        self._rotation_error = rotation_error
        self._instance_pose = instance_pose
        self._resolve = resolve
        self._sample_geometry_error = sample_geometry_error
        self._LocatorError = LocatorError
        self._ARRIVE_POSITION_M = ARRIVE_POSITION_M
        self._ARRIVE_ROTATION_DEG = ARRIVE_ROTATION_DEG
        self._OPEN_FOR_HALF_TURN = OPEN_FOR_HALF_TURN
        self._MotionError = MotionError
        self._check_workspace = check_workspace
        self._execute_group = execute_group
        self._mark_points = mark_points
        self._measure_normalized_point = measure_normalized_point
        self._measure_vector_3d = measure_vector_3d
        self._unpack = unpack
        self._ControlFault = ControlFault
        self._TaskTimeout = TaskTimeout
        self._UserStop = UserStop

        if simulation is not None:
            self.sim = simulation
            self._owns_sim = False
        else:
            selection = self.config.get("scene") or "template"
            scene_path = SCENES[selection] if selection in SCENES else Path(selection).expanduser().resolve()
            if not scene_path.is_file():
                raise ValueError(f"场景文件不存在：{scene_path}")
            self.sim = Simulation(
                scene_path,
                self.config["control"],
                self.events,
                viewer=viewer,
                realtime=realtime,
                stop_file=stop_file,
                robot=self.config.get("robot"),
                stop_requested=stop_requested,
            )
            self._owns_sim = True

        self.observer = Observer(self.sim, self.config["perception"])
        self.motion = (
            {name: Motion(self.sim, name) for name in self.sim.arms}
            if self.sim.dual_arm
            else Motion(self.sim)
        )

        self._locator_client = None
        if locator is not None:
            self._locator = locator
            self._locator_label = getattr(locator, "model", "custom-locator")
        elif demo:
            names = {self.sim.model.body(item.body).name: key for key, item in self.sim.instances.items()}
            self._locator = DemoLocator(names)
            self._locator_label = "demo-locator"
        elif self.config.get("locator_provider"):
            self._locator_client = LocatorClient(self.config["locator_provider"])
            self._locator = self._locator_client
            self._locator_label = self._locator_client.model
        else:
            self._locator = None
            self._locator_label = "disabled"
            self.supports_locate = False

        self.snapshots: OrderedDict = OrderedDict()
        self.locate_noise_m: float = float(self.config["perception"].get("locate_noise_m", 0.0))
        self.snapshot_cache_size: int = int(self.config["perception"].get("snapshot_cache_size", 16))
        self.max_locator_requests: int = int(self.config["perception"].get("max_locator_requests", 12))
        self.check_target_drift: bool = bool(self.config["perception"].get("check_target_drift", False))
        self.max_target_drift_m: float = float(self.config["perception"].get("max_target_drift_m", 0.008))
        self.locate_rng = random.Random()
        self.locate_estimates: dict = {}
        self.action_version = 0
        self.observation_id: str | None = None
        self._shown_cameras: dict[str, str] = {}
        self.located: dict[str, str] = {}
        self.located_labels: dict[str, str] = {}
        self.captures = 0
        self.locator_requests = 0
        self._last_state = self.sim.read_state()
        self._step_snapshot = None
        self._shared_snapshot_active = False
        self._task_id: str | None = None
        self._task_expected: tuple = ()
        self._task_initial: dict | None = None
        self._static_info_cache: dict | None = None

    def _translate_exc(self, exc: Exception) -> Exception:
        if isinstance(exc, self._UserStop):
            return BridgeUserStop(str(exc) or "用户中断")
        if isinstance(exc, self._TaskTimeout):
            return BridgeTaskTimeout(str(exc) or "任务超时")
        if isinstance(exc, self._ControlFault):
            return BridgeControlFault(str(exc) or "控制故障")
        return exc

    def _arm_state(self, state: dict, name: str | None) -> dict:
        return state["arms"][name] if self.sim.dual_arm else state

    def _build_static_info(self) -> dict:
        if self._static_info_cache is not None:
            return self._static_info_cache
        scene = self.sim.scene_prompt()
        caps = self.sim.capabilities()
        wrists = set(scene["wrist_cameras"])
        cameras = {}
        cam_params = caps.get("camera_parameters", {})
        for cam_name in self.sim.cameras:
            raw = cam_params.get(cam_name, {})
            if cam_name == self.sim.default_camera:
                role = "main"
            elif cam_name in wrists:
                role = "wrist"
            else:
                role = "fixed"
            entry: dict = {"role": role}
            if raw.get("parent_body") and raw["parent_body"] != "world":
                entry["parent_body"] = raw["parent_body"]
            if raw.get("vertical_fov_deg") is not None:
                entry["vertical_fov_deg"] = raw["vertical_fov_deg"]
            if raw.get("parent_body") == "world" and "initial_pose_world" in raw:
                entry["pose_world"] = raw["initial_pose_world"]
            for axis_key in ("arm", "image_right_dir", "image_down_dir", "view_forward_dir",
                             "image_right_tcp", "image_down_tcp", "view_forward_tcp"):
                if axis_key in raw:
                    entry[axis_key] = raw[axis_key]
            cameras[cam_name] = entry

        def _pack_arm_info(dofs: int, arm_cap: dict) -> dict:
            spec = {
                "dofs": dofs,
                "workspace_min_m": arm_cap["workspace_min_m"],
                "workspace_max_m": arm_cap["workspace_max_m"],
                "opening_range_m": _inward_range(arm_cap["opening_range_m"]),
                "approach_axis_tcp": arm_cap["approach_axis_tcp"],
                "closing_axis_tcp": arm_cap["closing_axis_tcp"],
                "pad_centers_in_tcp_m": arm_cap["pad_centers_in_tcp_m"],
                "max_payload_kg": arm_cap["max_payload_kg"],
            }
            for extra_key in (
                "base_position_m",
                "fingertip_offset_along_approach_m",
                "pad_length_m",
                "pad_width_m",
                "pad_thickness_m",
                "finger_outer_thickness_m",
            ):
                if extra_key in arm_cap:
                    spec[extra_key] = arm_cap[extra_key]
            return spec

        arms_info = {}
        if self.sim.dual_arm:
            for arm_name, arm_cap in caps["arms"].items():
                arms_info[arm_name] = _pack_arm_info(scene["arm_dofs"].get(arm_name, 6), arm_cap)
        else:
            arms_info["main"] = _pack_arm_info(scene["arm_dofs"].get("main", 6), caps)

        info: dict = {
            "backend": "mujoco",
            "robot": self.sim.robot,
            "scene": scene["name"],
            "coordinate_frame": {
                "name": "world",
                "units": "m",
                "euler_order": "XYZ_fixed",
                "description": (
                    "Right-handed world coordinate frame; positions, sizes, and gripper openings are in meters. "
                    "Absolute orientation euler_deg=[roll,pitch,yaw] (degrees) follows the right-hand rule around fixed X/Y/Z axes "
                    "in order Rz(yaw)@Ry(pitch)@Rx(roll); relative_rotation uses the same order with frame specifying starting TCP or world frame."
                ),
            },
            "arms": arms_info,
            "cameras": cameras,
            "default_camera": self.sim.default_camera,
            "capabilities": {
                "get_info": self.supports_get_info,
                "locate": self.supports_locate,
                "measure": self.supports_measure,
                "wait": self.supports_wait,
                "parallel_step_actions": True,
                "evaluation": self.supports_evaluation,
            },
        }
        if "table_top_z_m" in caps:
            info["table_top_z_m"] = caps["table_top_z_m"]
        if scene.get("additional_info"):
            info["additional_info"] = scene["additional_info"]
        self._static_info_cache = round_positions(info)
        return self._static_info_cache

    def _capture(self, task_id: str | None):
        self.captures += 1
        prefix = task_id or self._task_id or "session"
        item = self.observer.capture(f"{prefix}/obs-{self.captures}", self.action_version)
        self.snapshots[item.id] = item
        if len(self.snapshots) > self.snapshot_cache_size:
            expired, _ = self.snapshots.popitem(last=False)
            self.locate_estimates.pop(expired, None)
        return item

    def _get_or_capture_step_snapshot(self, task_id: str | None):
        if self._shared_snapshot_active:
            if self._step_snapshot is None:
                self._step_snapshot = self._capture(task_id)
            return self._step_snapshot
        return self._capture(task_id)

    def get_info(
        self,
        scope: str = "all",
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        self.check_abort()
        if scope not in ("all", "static", "state"):
            return ToolResult(error_payload("invalid_arguments", "scope must be one of: all, static, state"))
        payload: dict = {"status": "ok"}
        if scope in ("all", "static"):
            payload["static"] = self._build_static_info()
        if scope in ("all", "state"):
            self._last_state = self.sim.read_state()
            payload["state"] = compact_state(self._last_state)
        return ToolResult(round_positions(payload), warnings=tuple(self.poll_warnings()))

    def show(
        self,
        camera: str | None = None,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        self.check_abort()
        selected = camera or self.sim.default_camera
        if selected not in self.sim.cameras:
            return ToolResult(error_payload("invalid_arguments", f"Unknown camera: {selected}"))
        try:
            item = self._get_or_capture_step_snapshot(task_id)
        except (self._UserStop, self._TaskTimeout, self._ControlFault) as exc:
            raise self._translate_exc(exc) from exc
        is_new_snapshot = item.id != self.observation_id
        self.observation_id = item.id
        self._shown_cameras[selected] = item.id
        self._last_state = self._unpack(item.state)
        if is_new_snapshot:
            for key in [k for k, snap_id in self.located.items() if snap_id != item.id]:
                self.located.pop(key, None)
            for key in [k for k in self.located_labels if k not in self.located]:
                self.located_labels.pop(key, None)
        return ToolResult(
            payload={"status": "ok", "camera": selected},
            images=(item.views[selected].rgb,),
            warnings=tuple(self.poll_warnings()),
        )

    def measure(
        self,
        points: list[dict] | None = None,
        camera: str | None = None,
        *,
        vectors: list[dict] | None = None,
        annotate: bool = False,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        self.check_abort()
        selected = camera or self.sim.default_camera
        if selected not in self.sim.cameras:
            return ToolResult(error_payload("invalid_arguments", f"Unknown camera: {selected}"))

        has_points = points is not None
        has_vectors = vectors is not None
        if not has_points and not has_vectors:
            return ToolResult(error_payload("invalid_arguments", "At least one of `points` or `vectors` must be provided"))

        def _parse_xy(raw_xy, field_name: str) -> tuple[float, float] | ToolResult:
            if (
                not isinstance(raw_xy, (list, tuple))
                or len(raw_xy) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in raw_xy)
            ):
                return ToolResult(error_payload("invalid_arguments", f"{field_name} must be two finite numbers"))
            x_norm, y_norm = float(raw_xy[0]), float(raw_xy[1])
            if not (0.0 <= x_norm <= 1.0 and 0.0 <= y_norm <= 1.0):
                return ToolResult(error_payload("invalid_arguments", f"{field_name} must be within [0, 1]"))
            return (x_norm, y_norm)

        parsed_points: list[tuple[float, float, str | None]] = []
        if has_points:
            if not isinstance(points, list) or not points or len(points) > 16:
                return ToolResult(error_payload("invalid_arguments", "points must be a list of 1–16 items"))
            for idx, item in enumerate(points):
                if not isinstance(item, dict):
                    return ToolResult(error_payload("invalid_arguments", f"points[{idx}] must be an object"))
                xy_parsed = _parse_xy(item.get("xy"), f"points[{idx}].xy")
                if isinstance(xy_parsed, ToolResult):
                    return xy_parsed
                label = item.get("label")
                if label is not None and (not isinstance(label, str) or not label.strip()):
                    return ToolResult(error_payload("invalid_arguments", f"points[{idx}].label must be a non-empty string"))
                parsed_points.append((xy_parsed[0], xy_parsed[1], label))

        parsed_vectors: list[tuple[tuple[float, float], tuple[float, float], str | None]] = []
        if has_vectors:
            if not isinstance(vectors, list) or not vectors or len(vectors) > 16:
                return ToolResult(error_payload("invalid_arguments", "vectors must be a list of 1–16 items"))
            for idx, item in enumerate(vectors):
                if not isinstance(item, dict):
                    return ToolResult(error_payload("invalid_arguments", f"vectors[{idx}] must be an object"))
                p1_parsed = _parse_xy(item.get("point1"), f"vectors[{idx}].point1")
                if isinstance(p1_parsed, ToolResult):
                    return p1_parsed
                p2_parsed = _parse_xy(item.get("point2"), f"vectors[{idx}].point2")
                if isinstance(p2_parsed, ToolResult):
                    return p2_parsed
                label = item.get("label")
                if label is not None and (not isinstance(label, str) or not label.strip()):
                    return ToolResult(error_payload("invalid_arguments", f"vectors[{idx}].label must be a non-empty string"))
                parsed_vectors.append((p1_parsed, p2_parsed, label))

        snap_id = self._shown_cameras.get(selected)
        snapshot = self.snapshots.get(snap_id) if snap_id else None
        if snapshot is None:
            return ToolResult(
                error_payload("stale_observation", f"No observation frame available for camera {selected}; call show first before measure")
            )
        if snapshot.action_version != self.action_version:
            return ToolResult(
                error_payload(
                    "stale_observation",
                    f"Observation for camera {selected} is stale after robot motion; call show to capture a fresh frame before measure",
                )
            )
        view = snapshot.views[selected]
        if view.depth is None or view.projection is None:
            return ToolResult(error_payload("unsupported_tool", "Current observation snapshot is missing depth or camera projection data"))

        point_results: list[dict] = []
        point_markers: list[tuple[int, int, str, bool]] = []
        for idx, (x_norm, y_norm, label) in enumerate(parsed_points):
            (px, py), measured = self._measure_normalized_point(view.depth, view.projection, x_norm, y_norm)
            entry: dict = {"index": idx}
            if label is not None:
                entry["label"] = label
            entry["xy"] = [x_norm, y_norm]
            if measured is None:
                entry["status"] = "invalid_depth"
                entry["position_m"] = None
                point_markers.append((px, py, label or f"P{idx}", False))
            else:
                world_pos, depth_m, normal_world = measured
                entry["status"] = "ok"
                entry["position_m"] = world_pos
                entry["depth_m"] = depth_m
                if normal_world is not None:
                    entry["normal_world"] = normal_world
                point_markers.append((px, py, label or f"P{idx}", True))
            point_results.append(entry)

        vector_results: list[dict] = []
        vector_markers: list[tuple[int, int, int, int, str, bool]] = []
        for idx, ((x1, y1), (x2, y2), label) in enumerate(parsed_vectors):
            (px1, py1), measured1 = self._measure_normalized_point(view.depth, view.projection, x1, y1)
            (px2, py2), measured2 = self._measure_normalized_point(view.depth, view.projection, x2, y2)
            entry = {"index": idx}
            if label is not None:
                entry["label"] = label
            entry["point1"] = [x1, y1]
            entry["point2"] = [x2, y2]
            if measured1 is None or measured2 is None:
                entry["status"] = "invalid_depth"
                entry["point1_position_m"] = measured1[0] if measured1 is not None else None
                entry["point2_position_m"] = measured2[0] if measured2 is not None else None
                vector_markers.append((px1, py1, px2, py2, label or f"V{idx}", False))
            else:
                pos1, pos2 = measured1[0], measured2[0]
                metrics = self._measure_vector_3d(pos1, pos2)
                entry["status"] = metrics["status"]
                entry["point1_position_m"] = pos1
                entry["point2_position_m"] = pos2
                entry["delta_m"] = metrics["delta_m"]
                entry["length_m"] = metrics["length_m"]
                if metrics["status"] == "ok":
                    entry["direction_world"] = metrics["direction_world"]
                    entry["yaw_deg"] = metrics["yaw_deg"]
                    entry["elevation_deg"] = metrics["elevation_deg"]
                vector_markers.append((px1, py1, px2, py2, label or f"V{idx}", metrics["status"] == "ok"))
            vector_results.append(entry)

        all_entries = [*point_results, *vector_results]
        status = "ok" if all(item["status"] == "ok" for item in all_entries) else "partial"
        payload: dict = {"status": status, "camera": selected}
        if has_points:
            payload["points"] = point_results
        if has_vectors:
            payload["vectors"] = vector_results

        if self.debug and hasattr(self.sim, "set_debug_markers"):
            markers_3d = [
                {
                    "pos": item["position_m"],
                    "label": f"P{item['index']}:{item['label']}" if item.get("label") else f"P{item['index']}",
                    "rgba": _DEBUG_MARKER_PALETTE[idx % len(_DEBUG_MARKER_PALETTE)],
                }
                for idx, item in enumerate(point_results)
                if item.get("status") == "ok" and item.get("position_m") is not None
            ]
            color_offset = len(point_results)
            for idx, item in enumerate(vector_results):
                p1 = item.get("point1_position_m")
                p2 = item.get("point2_position_m")
                if p1 is not None and p2 is not None:
                    markers_3d.append(
                        {
                            "pos": p1,
                            "to_pos": p2,
                            "label": f"V{item['index']}:{item['label']}" if item.get("label") else f"V{item['index']}",
                            "rgba": _DEBUG_MARKER_PALETTE[(color_offset + idx) % len(_DEBUG_MARKER_PALETTE)],
                        }
                    )
            self.sim.set_debug_markers(markers_3d)

        images: tuple[bytes, ...] = ()
        if annotate:
            images = (self._mark_points(view.rgb, point_markers, vector_markers=vector_markers),)
            payload["annotated"] = True
        return ToolResult(round_positions(payload), images=images, warnings=tuple(self.poll_warnings()))

    def wait(
        self,
        seconds: float,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        self.check_abort()
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds):
            return ToolResult(error_payload("invalid_arguments", "seconds must be a finite number"))
        duration = float(seconds)
        if not 0.05 <= duration <= 10.0:
            return ToolResult(error_payload("invalid_arguments", "seconds must be within 0.05–10.0 s"))
        try:
            self.sim.hold(duration)
        except (self._UserStop, self._TaskTimeout, self._ControlFault) as exc:
            raise self._translate_exc(exc) from exc
        self.action_version += 1
        self._mujoco.mj_forward(self.sim.model, self.sim.data)
        self._last_state = self.sim.read_state()
        warnings = tuple(self.poll_warnings())
        return ToolResult(
            round_positions({"status": "ok", "waited_s": duration, "state": compact_state(self._last_state)}),
            warnings=warnings,
        )

    def locate(
        self,
        query: str,
        camera: str | None = None,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        self.check_abort()
        if self._locator is None:
            return ToolResult(error_payload("unsupported_tool", "Locator model is not configured in the MuJoCo backend"))
        cleaned = query.strip()
        if not cleaned or NON_CATEGORY_QUERY.search(cleaned):
            return ToolResult(error_payload("invalid_query", LOCATE_QUERY_ERROR))
        if self.locator_requests >= self.max_locator_requests:
            return ToolResult(error_payload("locator_budget", "Reached locator model request limit"))
        selected = camera or self.sim.default_camera
        if selected not in self.sim.cameras:
            return ToolResult(error_payload("invalid_arguments", f"Unknown camera: {selected}"))
        try:
            item = self._get_or_capture_step_snapshot(task_id)
            self.locator_requests += 1
            request = {
                "task_id": task_id or self._task_id or "locate",
                "query": cleaned,
                "snapshot_id": item.id,
                "views": {selected: item.views[selected]},
            }
            selection = self._locator.select(
                request,
                check_abort=self.check_abort,
                idle_tick=self.idle_tick,
            )
            validate(selection, SELECTION)
            result = self._resolve(selection, item, selected)
        except (self._UserStop, self._TaskTimeout, self._ControlFault) as exc:
            raise self._translate_exc(exc) from exc
        except (BridgeUserStop, BridgeTaskTimeout, BridgeControlFault):
            raise
        except self._LocatorError as exc:
            return ToolResult(error_payload("model_error", str(exc)))
        except ValueError as exc:
            return ToolResult(error_payload("invalid_selection", str(exc)))

        objects = result.get("objects", ())
        for obj in objects:
            self.located[obj["id"]] = item.id
            self.located_labels[obj["id"]] = obj.get("match") or cleaned
        if self.locate_noise_m and objects:
            estimates = self.locate_estimates.setdefault(item.id, {}).setdefault(selected, {})
            for obj in objects:
                instance_id = obj["id"]
                if instance_id not in estimates:
                    estimates[instance_id] = self._sample_geometry_error(
                        item.geometry[selected][instance_id], self.locate_noise_m, self.locate_rng
                    )
                obj.update(estimates[instance_id])
        return ToolResult(round_positions(result), warnings=tuple(self.poll_warnings()))

    def _engaged_instance_ids(self) -> set[str]:
        engaged = {item.held[0].id for item in self.sim.arms.values() if item.held}
        for arm in self.sim.arms.values():
            fb = arm.pad_feedback()
            bilateral = fb.get("bilateral_object_id")
            if bilateral:
                engaged.add(bilateral)
            # Exempt articulated (non-free) objects currently contacted by gripper pads (e.g. drawer handles).
            contacts = fb.get("contacts") or {}
            for key in (*contacts.get("left", ()), *contacts.get("right", ())):
                inst = self.sim.instances.get(key)
                if inst is not None and inst.free_address is None:
                    engaged.add(key)
        return engaged

    def _check_freshness(self, args: dict, arm) -> None:
        limit = self.max_target_drift_m
        has_pos = args.get("position_m") is not None
        has_rel_trans = args.get("relative_translation") is not None
        relative = (not has_pos) and (not has_rel_trans) and "opening_m" not in args
        needs_tcp = relative or has_rel_trans or "opening_m" in args or args.get("euler_deg") is None
        expected = self._arm_state(self._last_state, arm.name)["tcp"]
        actual = self._pose(arm.tcp, arm.tcp_rotation)
        if needs_tcp and _pose_drift(
            expected, actual, limit, euler_matrix=self._euler_matrix, rotation_error=self._rotation_error
        ):
            self._last_state = self.sim.read_state()
            raise BridgeToolError("stale_observation", "TCP has drifted; re-observe or re-locate before moving")
        if not has_pos or not self.check_target_drift:
            return
        carried = self._engaged_instance_ids()
        for key, snap_id in list(self.located.items()):
            if key in carried:
                continue
            snapshot = self.snapshots.get(snap_id)
            instance = self.sim.instances.get(key)
            if instance is None:
                continue
            label = self.located_labels.get(key)
            subject = f"target object '{label}'" if label else f"target object ({key})"
            if snapshot is None:
                reason = "previous observation snapshot expired"
            else:
                observed = snapshot.instance_poses[key]
                current = self._instance_pose(self.sim.data, instance)
                displacement, angle = _pose_drift_metrics(
                    observed, current, euler_matrix=self._euler_matrix, rotation_error=self._rotation_error
                )
                if displacement <= limit and angle <= math.radians(5):
                    continue
                distance = f"{limit * 1000:.{MILLIMETER_DECIMALS}f} mm"
                disp_text = f"{displacement * 1000:.{MILLIMETER_DECIMALS}f} mm"
                angle_text = f"{math.degrees(angle):.1f} deg"
                reason = f"shifted by {disp_text} / rotated by {angle_text} since last locate (threshold {distance} / 5 deg)"
            raise BridgeToolError(
                "stale_observation",
                f"Observation for {subject} is stale ({reason}). Re-locate and recompute the target.",
            )

    def _prepare_action(self, tool: str, args: dict):
        arm_name = args.get("arm")
        if arm_name not in self.sim.arms:
            raise BridgeToolError("invalid_arguments", f"Unknown arm: {arm_name}")
        arm = self.sim.arms[arm_name]
        self._check_freshness(args, arm)
        p0, r0 = arm.tcp, arm.tcp_rotation
        target, rotation, relative = p0, r0, None
        speed_scale = 1.0
        if tool == "move":
            raw_pos = args.get("position_m")
            raw_rel_trans = args.get("relative_translation")
            if raw_pos is not None and raw_rel_trans is not None:
                raise BridgeToolError("invalid_arguments", "Cannot specify both absolute position_m and relative_translation")
            if raw_pos is not None:
                target = np.asarray(raw_pos, dtype=float)
                if not np.all(np.isfinite(target)):
                    raise BridgeToolError("invalid_arguments", "position_m must contain finite numbers")
            elif raw_rel_trans is not None:
                frame = raw_rel_trans["frame"]
                delta = np.asarray(raw_rel_trans["delta_m"], dtype=float)
                if not np.all(np.isfinite(delta)):
                    raise BridgeToolError("invalid_arguments", "relative_translation delta_m must contain finite numbers")
                target = p0 + (r0 @ delta if frame == "tcp" else delta)
            absolute = args.get("euler_deg")
            increment = args.get("relative_rotation")
            if absolute is not None and increment is not None:
                raise BridgeToolError("invalid_arguments", "Cannot specify both absolute euler_deg and relative_rotation")
            if absolute is not None:
                rotation = self._euler_matrix(absolute)
            elif increment is not None:
                if args.get("path", "line") != "line":
                    raise BridgeToolError("invalid_arguments", "relative_rotation only supports path=line")
                frame = increment["frame"]
                angles = np.asarray(increment["euler_deg"], dtype=float)
                delta = self._euler_matrix(angles)
                rotation = r0 @ delta if frame == "tcp" else delta @ r0
                relative = (frame, angles)
            elif raw_pos is None and raw_rel_trans is None:
                raise BridgeToolError("invalid_arguments", "Must specify at least one of position_m, relative_translation, euler_deg, or relative_rotation")
            if raw_pos is not None or raw_rel_trans is not None:
                self._check_workspace(
                    target, arm.settings["workspace_min_m"], arm.settings["workspace_max_m"], phase="Target"
                )
            if "speed_scale" in args and args["speed_scale"] is not None:
                raw_scale = args["speed_scale"]
                if (
                    isinstance(raw_scale, bool)
                    or not isinstance(raw_scale, (int, float))
                    or not math.isfinite(raw_scale)
                    or not 0.1 <= float(raw_scale) <= 1.0
                ):
                    raise BridgeToolError("invalid_arguments", "speed_scale must be within 0.1–1.0")
                speed_scale = float(raw_scale)
        return arm, (p0, r0), target, rotation, relative, speed_scale

    def move(
        self,
        arguments: dict,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        return self.execute_actions(
            [ActionCommand(call_id if call_id is not None else "move", "move", arguments, batch_id=batch_id, step=step)],
            batch_id=batch_id,
            step=step,
            task_id=task_id,
        )[0]

    def grip(
        self,
        arguments: dict,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        return self.execute_actions(
            [ActionCommand(call_id if call_id is not None else "grip", "grip", arguments, batch_id=batch_id, step=step)],
            batch_id=batch_id,
            step=step,
            task_id=task_id,
        )[0]

    def execute_actions(
        self,
        actions: list[ActionCommand],
        *,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> list[ToolResult]:
        sim = self.sim
        self.check_abort()
        self._mujoco.mj_forward(sim.model, sim.data)
        prepared = []
        plans = []
        plan_error = None
        action_index = None
        moving_jaws = {cmd.arguments.get("arm") for cmd in actions if cmd.tool == "grip"}
        before = sim.step_count
        old_held = {arm.name: arm.held[0].id for arm in sim.arms.values() if arm.held}
        sim.stage = actions[0].tool if len(actions) == 1 else "batch"
        interruption: Exception | None = None
        try:
            for action_index, cmd in enumerate(actions):
                arm, *target = self._prepare_action(cmd.tool, cmd.arguments)
                prepared.append((arm, target))
                arm.active = True
            action_index = None
            grouped = sim.dual_arm or len(actions) > 1
            for action_index, (cmd, (arm, target)) in enumerate(zip(actions, prepared)):
                motion = self.motion[arm.name] if sim.dual_arm else self.motion
                args = cmd.arguments
                if cmd.tool == "move":
                    start_pose, goal_pos, goal_rot, rel_rot, speed_scale = target
                    pad_free = arm.pad_feedback()["status"] == "no_contact"
                    free = (
                        args.get("position_m") is not None
                        and args.get("relative_translation") is None
                        and rel_rot is None
                        and arm.contact_instance is None
                        and arm.held is None
                        and not arm.slipped_item
                        and pad_free
                        and arm.name not in moving_jaws
                    )
                    path = args.get("path", "auto" if free else "line")
                    near = (args.get("position_m") is not None or args.get("relative_translation") is not None) and rel_rot is None
                    half_turn = (
                        free
                        and args.get("euler_deg") is not None
                        and arm.jaw_opening() >= self._OPEN_FOR_HALF_TURN * arm.max_opening_m
                        and pad_free
                    )
                    if grouped:
                        plan = motion.plan_move(
                            start_pose,
                            goal_pos,
                            goal_rot,
                            rel_rot,
                            path,
                            near,
                            half_turn,
                            check_combined=sim.dual_arm and len(actions) == 1,
                            speed_scale=speed_scale,
                        )
                    else:
                        plan = motion.move_pose(
                            start_pose, goal_pos, goal_rot, rel_rot, path, near, half_turn, speed_scale=speed_scale
                        )
                        statuses = ["ok"]
                    plans.append((motion, plan))
                elif grouped:
                    plans.append((motion, motion.plan_opening(args["opening_m"])))
                else:
                    statuses = [motion.set_opening(args["opening_m"])]
            action_index = None
            if grouped:
                statuses = self._execute_group(sim, plans)
            outcome = {"executed": "full"}
        except (
            self._MotionError,
            BridgeToolError,
            ValueError,
            OverflowError,
            self._UserStop,
            self._TaskTimeout,
            self._ControlFault,
            KeyboardInterrupt,
        ) as exc:
            executed = "partial" if sim.step_count > before else "none"
            plan_error = exc
            code = getattr(
                exc,
                "code",
                "invalid_arguments" if isinstance(exc, (ValueError, OverflowError)) else type(exc).__name__,
            )
            fault_index = action_index if action_index is not None else getattr(exc, "action_index", None)
            if isinstance(fault_index, int) and 0 <= fault_index < len(actions):
                statuses = ["error" if i == fault_index else "aborted" for i in range(len(actions))]
            else:
                statuses = ["error"] * len(actions)
            outcome = {"code": code, "message": str(exc) or "用户中断", "executed": executed}
            if isinstance(exc, (self._UserStop, self._TaskTimeout, self._ControlFault)):
                interruption = self._translate_exc(exc)
            elif isinstance(exc, KeyboardInterrupt):
                interruption = BridgeUserStop("用户中断")
            elif executed == "partial" and not isinstance(exc, self._MotionError):
                interruption = BridgeUnknownExecution("动作执行状态未知，已停止任务")
            outcome["recoverable"] = interruption is None
            if executed == "partial":
                if interruption is None:
                    sim.hold_position()
                else:
                    sim.emergency_hold()
        except Exception as exc:
            interruption = BridgeUnknownExecution("动作执行状态未知，已停止任务")
            sim.emergency_hold()
            statuses = ["error"] * len(actions)
            outcome = {
                "code": "unknown_execution",
                "message": str(interruption),
                "executed": "unknown",
                "recoverable": False,
            }
            plan_error = exc
        finally:
            for arm in sim.arms.values():
                arm.contact_instance = None
                arm.active = False
            sim.stage = "awaiting_model"

        steps_used = sim.step_count - before
        self._mujoco.mj_forward(sim.model, sim.data)
        self._last_state = sim.read_state()
        warnings = tuple(self.poll_warnings())
        replies: list[ToolResult] = []
        for index, (cmd, status) in enumerate(zip(actions, statuses)):
            args = cmd.arguments
            name = args.get("arm")
            state = self._arm_state(self._last_state, name) if name in sim.arms else None
            if status == "aborted":
                result: dict = {"status": "aborted", "executed": outcome["executed"], "arguments": args}
                if state is not None:
                    result["contact"] = state["pad_feedback"]
                    result["held_object_id"] = state["held_object_id"]
                if cmd.tool == "move":
                    result["actual"] = state["tcp"] if state else None
                else:
                    result["requested_opening_m"] = args.get("opening_m")
                    if state is not None:
                        result["measured_opening_m"] = state["opening_m"]
                        result["drive_target_opening_m"] = state["drive_target_opening_m"]
                replies.append(ToolResult(round_positions(result), warnings=warnings if index == len(actions) - 1 else ()))
                continue
            result = {"status": status, **outcome, "arguments": args}
            if state is not None:
                result["contact"] = state["pad_feedback"]
                result["held_object_id"] = state["held_object_id"]
            if cmd.tool == "move":
                code = outcome.get("code", "")
                planning_failure = code.startswith("ik_") or code == "path_collision"
                ik_error = outcome["message"] if planning_failure and action_index in (None, index) else None
                result.update(
                    actual=state["tcp"] if state else None,
                    path=None,
                    planned=None,
                    reached=False,
                    steps_used=steps_used,
                    ik_error=ik_error,
                )
                if ik_error and getattr(plan_error, "alternatives", None):
                    result["alternatives"] = plan_error.alternatives
                if index < len(prepared):
                    arm, (start, target, rotation, _, _) = prepared[index]
                    plan = plans[index][1] if index < len(plans) else getattr(plan_error, "trajectory", None)
                    result.update(
                        _move_feedback(
                            arm,
                            start,
                            target,
                            rotation,
                            plan,
                            status,
                            axis_rotation=self._axis_rotation,
                            pose=self._pose,
                            rotation_error=self._rotation_error,
                            arrive_position_m=self._ARRIVE_POSITION_M,
                            arrive_rotation_deg=self._ARRIVE_ROTATION_DEG,
                        )
                    )
            else:
                result["requested_opening_m"] = args.get("opening_m")
                if state is not None:
                    result["measured_opening_m"] = state["opening_m"]
                    result["drive_target_opening_m"] = state["drive_target_opening_m"]
            replies.append(ToolResult(round_positions(result), warnings=warnings if index == len(actions) - 1 else ()))

        if outcome["executed"] != "none":
            self.action_version += 1
            for arm_name, held_id in old_held.items():
                if self._arm_state(self._last_state, arm_name)["held_object_id"] != held_id:
                    self.located.pop(held_id, None)
                    self.located_labels.pop(held_id, None)
        if interruption is not None:
            raise interruption
        return replies

    def warmup(self) -> None:
        try:
            self.sim.hold(0.5)
        except (self._UserStop, self._TaskTimeout, self._ControlFault) as exc:
            raise self._translate_exc(exc) from exc

    def _clear_snapshots(self) -> None:
        self.snapshots.clear()
        self._shown_cameras.clear()
        self.locate_estimates.clear()
        self.located.clear()
        self.located_labels.clear()
        self.observation_id = None
        self._step_snapshot = None

    def begin_task(self, task_id: str, task: str, *, deadline_s: float | None = None) -> dict:
        self._clear_snapshots()
        self._task_id = task_id
        self.locator_requests = 0
        self._task_expected = self._expected_placements(self.sim, task)
        self._task_initial = self._capture_state(self.sim)
        deadline = time.monotonic() + deadline_s if deadline_s is not None else None
        self.sim.begin_task(deadline)
        self._last_state = self.sim.read_state()
        return {"has_evaluation": bool(self._task_expected)}

    def end_task(self, task_id: str) -> dict:
        self.sim.deadline = None
        self.sim.forward()
        evaluation = self._evaluate(self.sim, self._task_expected, self._task_initial)
        held = [
            f"{arm.name}={arm.held[0].id}" if arm.name else arm.held[0].id
            for arm in self.sim.arms.values()
            if arm.held
        ]
        self._clear_snapshots()
        return {
            "evaluation": round_positions(evaluation),
            "state": round_positions(self.sim.read_state()),
            "held": held,
            "metrics": {
                "physics_steps": self.sim.step_count,
                "bilateral_contact_steps": self.sim.contact_steps,
                "max_joint_tracking_error_rad": self.sim.max_tracking_error_rad,
                "locator_requests": self.locator_requests,
            },
        }

    def begin_step(self, batch_id: int | None = None, step: int = 0, *, shared_snapshot: bool = False) -> None:
        self._shared_snapshot_active = shared_snapshot
        self._step_snapshot = None

    def end_step(self) -> None:
        self._shared_snapshot_active = False
        self._step_snapshot = None

    def evaluate_task(self, task_id: str) -> dict | None:
        if not self._task_expected:
            return None
        return round_positions(self._evaluate(self.sim, self._task_expected, self._task_initial))

    def idle_tick(self, dt: float = 0.02, *, paused: bool = False) -> None:
        try:
            if paused:
                self.sim.sync_viewer()
                time.sleep(dt)
            else:
                self.sim.hold(dt, paced=True)
        except (self._UserStop, self._TaskTimeout, self._ControlFault) as exc:
            raise self._translate_exc(exc) from exc

    def check_abort(self) -> None:
        try:
            self.sim.check_abort()
        except (self._UserStop, self._TaskTimeout, self._ControlFault) as exc:
            raise self._translate_exc(exc) from exc

    def poll_warnings(self) -> list[dict]:
        warnings = self.sim.grasp_warnings.copy()
        self.sim.grasp_warnings.clear()
        if warnings:
            self._last_state = self.sim.read_state()
        dropped_keys = {
            (w.get("arm"), w.get("object_id"))
            for w in warnings
            if w.get("code") == "object_dropped" and w.get("object_id") is not None
        }
        collapsed: list[dict] = []
        for warning in warnings:
            obj_id = warning.get("object_id")
            self.located.pop(obj_id, None)
            self.located_labels.pop(obj_id, None)
            if warning.get("code") == "grasp_slipped" and (warning.get("arm"), obj_id) in dropped_keys:
                continue
            cleaned = {k: v for k, v in warning.items() if k != "object_id"}
            if cleaned not in collapsed:
                collapsed.append(cleaned)
        return collapsed

    def emergency_stop(self, reason: str = "") -> dict:
        self.sim.emergency_hold()
        held = [
            f"{arm.name}={arm.held[0].id}" if arm.name else arm.held[0].id
            for arm in self.sim.arms.values()
            if arm.held
        ]
        return {"status": "ok", "held": held, "reason": reason}

    def summary_label(self) -> str:
        return (
            f"mujoco · {self.sim.robot} · {self.sim.scene_path.name} · "
            f"相机 {', '.join(self.sim.cameras)} · 定位 {self._locator_label}"
        )

    def close(self) -> None:
        if self._locator_client is not None:
            self._locator_client.close()
        self.observer.close()
        if self._owns_sim:
            self.sim.close()
