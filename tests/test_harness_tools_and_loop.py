"""Backend-agnostic harness tests: local tools, get_info lifecycle, edit_skill, batching, warnings & safety."""

from contextlib import redirect_stdout
from dataclasses import dataclass
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from bridge.base import RobotBridge
from bridge.protocol import (
    ActionCommand,
    BridgeControlFault,
    BridgeUserStop,
    ToolBatch,
    ToolCall,
    ToolResult,
    error_payload,
)
from harness.config import DEFAULTS
from harness.episode import Harness
from harness.events import EventLog
from harness.gateway import ModelReply, main_history
from harness.prompt import build_system_prompt
from harness.protocol import Decision


JPEG_A = b"\xff\xd8\xff\xe0FAKEJPEG_A\xff\xd9"
JPEG_B = b"\xff\xd8\xff\xe0FAKEJPEG_B\xff\xd9"


class FakeRobotBridge(RobotBridge):
    """Configurable in-memory RobotBridge for testing harness behavior with zero simulator dependency."""

    def __init__(
        self,
        *,
        arms=("left", "right"),
        cameras=("head", "left_wrist"),
        supports_get_info=True,
        supports_locate=True,
        supports_measure=False,
        supports_evaluation=False,
    ):
        self.supports_get_info = supports_get_info
        self.supports_locate = supports_locate
        self.supports_measure = supports_measure
        self.supports_evaluation = supports_evaluation
        self._arm_names = tuple(arms)
        self._camera_names = tuple(cameras)
        self.default_camera = cameras[0] if cameras else None
        self.calls: list[tuple[str, dict]] = []
        self.idle_ticks = 0
        self.emergency_stops: list[str] = []
        self.pending_warnings: list[dict] = []
        self.next_action_warnings: list[dict] = []
        self.fail_next_action: Exception | None = None
        self.evaluation_result: dict | None = None
        self._snap_seq = 0
        self.step_begins: list[tuple[int | None, int, bool]] = []
        self._state = {
            "arms": {
                name: {
                    "tcp": {"position_m": [0.0, 0.3, 0.9], "euler_deg": [180.0, 0.0, -90.0]},
                    "opening_m": 0.08,
                    "contact": "no_contact",
                }
                for name in arms
            }
        } if len(arms) > 1 else {
            "tcp": {"position_m": [0.0, 0.3, 0.9], "euler_deg": [180.0, 0.0, -90.0]},
            "opening_m": 0.08,
            "contact": "no_contact",
        }

    def get_info(self, scope="all", *, call_id=None, batch_id=None, step=None, task_id=None):
        self.calls.append(
            ("get_info", {"scope": scope, "call_id": call_id, "batch_id": batch_id, "step": step, "task_id": task_id})
        )
        if not self.supports_get_info:
            return ToolResult(error_payload("unsupported_tool", "not supported"))
        payload: dict = {"status": "ok"}
        if scope in ("all", "static"):
            payload["static"] = {
                "backend": "fake",
                "robot": "fake-bot",
                "scene": "bench",
                "coordinate_frame": {"name": "world", "units": "m", "description": "右手世界坐标系"},
                "arms": {name: {"dofs": 6, "opening_range_m": [0.0, 0.08]} for name in self._arm_names},
                "cameras": {
                    cam: {"role": "main" if cam == self.default_camera else "wrist"}
                    for cam in self._camera_names
                },
                "default_camera": self.default_camera,
                "capabilities": {
                    "get_info": self.supports_get_info,
                    "locate": self.supports_locate,
                    "measure": self.supports_measure,
                    "evaluation": self.supports_evaluation,
                },
            }
        if scope in ("all", "state"):
            payload["state"] = self._state
        return ToolResult(payload)

    def begin_step(self, batch_id=None, step=0, *, shared_snapshot=False):
        self.step_begins.append((batch_id, step, shared_snapshot))

    def show(self, camera=None, *, call_id=None, batch_id=None, step=None, task_id=None):
        cam = camera or self.default_camera or "cam0"
        self.calls.append(
            (
                "show",
                {"camera": cam, "call_id": call_id, "batch_id": batch_id, "step": step, "task_id": task_id},
            )
        )
        return ToolResult({"status": "ok", "camera": cam}, images=(JPEG_A,))

    def locate(self, query, camera=None, *, call_id=None, batch_id=None, step=None, task_id=None):
        cam = camera or self.default_camera or "cam0"
        self.calls.append(
            (
                "locate",
                {
                    "query": query,
                    "camera": cam,
                    "call_id": call_id,
                    "batch_id": batch_id,
                    "step": step,
                    "task_id": task_id,
                },
            )
        )
        return ToolResult(
            {
                "status": "found",
                "camera": cam,
                "objects": [{"position_m": [0.1, 0.25, 0.8], "euler_deg": [0.0, 0.0, 0.0], "size_local_m": [0.05, 0.05, 0.05]}],
                "unresolved": [],
            }
        )

    def measure(
        self,
        points=None,
        camera=None,
        *,
        vectors=None,
        annotate=False,
        call_id=None,
        batch_id=None,
        step=None,
        task_id=None,
    ):
        import math

        cam = camera or self.default_camera or "cam0"
        self.calls.append(
            (
                "measure",
                {
                    "points": points,
                    "vectors": vectors,
                    "camera": cam,
                    "annotate": annotate,
                    "call_id": call_id,
                    "batch_id": batch_id,
                    "step": step,
                    "task_id": task_id,
                },
            )
        )
        if not self.supports_measure:
            return ToolResult(error_payload("unsupported_tool", "not supported"))
        if not points and not vectors:
            return ToolResult(error_payload("invalid_arguments", "points 和 vectors 至少提供一项"))
        payload = {"status": "ok", "camera": cam}
        if points is not None:
            payload["points"] = [
                {
                    "index": idx,
                    **({"label": item["label"]} if "label" in item else {}),
                    "xy": item["xy"],
                    "status": "ok",
                    "position_m": [0.123456, 0.25, 0.785],
                    "depth_m": 0.654321,
                    "normal_world": [0.0, 0.0, 1.0],
                }
                for idx, item in enumerate(points)
            ]
        if vectors is not None:
            measured_vectors = []
            for idx, item in enumerate(vectors):
                x1, y1 = item["point1"]
                x2, y2 = item["point2"]
                p1 = [float(x1) * 0.4, float(y1) * 0.4, 0.785]
                p2 = [float(x2) * 0.4, float(y2) * 0.4, 0.785 + (float(x2) - float(x1)) * 0.2]
                dx, dy, dz = p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]
                length = math.sqrt(dx * dx + dy * dy + dz * dz)
                entry = {
                    "index": idx,
                    **({"label": item["label"]} if "label" in item else {}),
                    "point1": item["point1"],
                    "point2": item["point2"],
                    "point1_position_m": p1,
                    "point2_position_m": p2,
                    "delta_m": [dx, dy, dz],
                    "length_m": length,
                }
                if length <= 1e-6:
                    entry["status"] = "degenerate"
                    payload["status"] = "partial"
                else:
                    entry["status"] = "ok"
                    entry["direction_world"] = [dx / length, dy / length, dz / length]
                    entry["yaw_deg"] = math.degrees(math.atan2(dy, dx))
                    entry["elevation_deg"] = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
                measured_vectors.append(entry)
            payload["vectors"] = measured_vectors
        images = ()
        if annotate:
            payload["annotated"] = True
            images = (JPEG_B,)
        return ToolResult(payload, images=images)

    def wait(self, seconds, *, call_id=None, batch_id=None, step=None, task_id=None):
        self.calls.append(
            (
                "wait",
                {"seconds": float(seconds), "call_id": call_id, "batch_id": batch_id, "step": step, "task_id": task_id},
            )
        )
        return ToolResult({"status": "ok", "waited_s": float(seconds), "state": self._state})

    def move(self, arguments, *, call_id=None, batch_id=None, step=None, task_id=None):
        return self.execute_actions(
            [ActionCommand(call_id if call_id is not None else "m", "move", arguments, batch_id=batch_id, step=step)],
            batch_id=batch_id,
            step=step,
            task_id=task_id,
        )[0]

    def grip(self, arguments, *, call_id=None, batch_id=None, step=None, task_id=None):
        return self.execute_actions(
            [ActionCommand(call_id if call_id is not None else "g", "grip", arguments, batch_id=batch_id, step=step)],
            batch_id=batch_id,
            step=step,
            task_id=task_id,
        )[0]

    def execute_actions(self, actions, *, batch_id=None, step=None, task_id=None):
        self.calls.append(
            (
                "execute_actions",
                {
                    "tools": [(a.tool, a.arguments) for a in actions],
                    "call_ids": [a.call_id for a in actions],
                    "batch_id": batch_id,
                    "step": step,
                    "task_id": task_id,
                },
            )
        )
        if self.fail_next_action is not None:
            exc = self.fail_next_action
            self.fail_next_action = None
            raise exc
        warnings = tuple(self.next_action_warnings)
        self.next_action_warnings.clear()
        results = []
        for idx, cmd in enumerate(actions):
            w = warnings if idx == len(actions) - 1 else ()
            if cmd.tool == "move":
                pos = cmd.arguments.get("position_m") or [0.0, 0.3, 0.9]
                rot = cmd.arguments.get("euler_deg") or [180.0, 0.0, -90.0]
                if "arms" in self._state and cmd.arguments.get("arm") in self._state["arms"]:
                    self._state["arms"][cmd.arguments["arm"]]["tcp"] = {"position_m": pos, "euler_deg": rot}
                elif "tcp" in self._state:
                    self._state["tcp"] = {"position_m": pos, "euler_deg": rot}
                results.append(
                    ToolResult(
                        {
                            "status": "ok",
                            "actual": {"position_m": pos, "euler_deg": rot},
                            "path": cmd.arguments.get("path", "line"),
                            "reached": True,
                            "executed": "full",
                        },
                        warnings=w,
                    )
                )
            else:
                opening = cmd.arguments["opening_m"]
                if "arms" in self._state and cmd.arguments.get("arm") in self._state["arms"]:
                    self._state["arms"][cmd.arguments["arm"]]["opening_m"] = opening
                elif "opening_m" in self._state:
                    self._state["opening_m"] = opening
                results.append(
                    ToolResult(
                        {
                            "status": "ok",
                            "measured_opening_m": opening,
                            "contact": "no_contact",
                            "executed": "full",
                        },
                        warnings=w,
                    )
                )
        return results

    def evaluate_task(self, task_id):
        return self.evaluation_result

    def end_task(self, task_id):
        return {"evaluation": self.evaluation_result or {"truth_success": None}, "state": self._state}

    def idle_tick(self, dt=0.02, *, paused=False):
        self.idle_ticks += 1
        time.sleep(0.002)

    def poll_warnings(self):
        out = list(self.pending_warnings)
        self.pending_warnings.clear()
        return out

    def emergency_stop(self, reason=""):
        self.emergency_stops.append(reason)
        return {"status": "ok"}


@dataclass
class _ScriptedPending:
    value: object
    task_id: str
    batch_id: int
    role: str
    model: str
    deadline: float
    delay_polls: int = 0

    def poll(self):
        if self.delay_polls > 0:
            self.delay_polls -= 1
            return None
        return ModelReply(self.value, 0.01, 1, {"input_tokens": 10, "output_tokens": 5}, None)


class ScriptedGateway:
    """Deterministic main model driver recording every context snapshot passed to decide()."""

    def __init__(self, script, *, delay_polls=0, full_context=True, action_mode="json"):
        self.script = list(script)
        self.delay_polls = delay_polls
        self.full_context = full_context
        self.action_mode = action_mode
        self.pending = None
        self.num = 0
        self.seen_contexts: list[dict] = []
        self.seen_specs = []

    def decide(self, context, tool_specs):
        self.num += 1
        batch_id = self.num
        self.seen_contexts.append(
            {
                "has_state": "state" in context,
                "state": context.get("state"),
                "images": len(context.get("images", ())),
                "plan": list(context.get("plan", ())),
                "turns": list(context.get("turns", ())),
                "errors": list(context.get("errors", ())),
                "skills": dict(context.get("skills", {})),
            }
        )
        self.seen_specs.append(tool_specs)
        item = self.script.pop(0)
        value = item(batch_id, context) if callable(item) else item
        self.pending = _ScriptedPending(
            value, context["task_id"], batch_id, "main", "scripted", time.monotonic() + 5, delay_polls=self.delay_polls
        )
        return self.pending

    def release(self):
        self.pending = None


class HarnessToolsAndLoopTests(unittest.TestCase):
    def test_startup_get_info_on_demand_query_and_flat_ids(self):
        bridge = FakeRobotBridge(arms=("left", "right"))
        gateway = ScriptedGateway(
            [
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [
                            {"steps": 0, "name": "move", "arguments": {"arm": "left", "position_m": [0.1, 0.2, 0.85]}},
                            {"steps": 1, "name": "get_info", "arguments": {"scope": "state"}},
                        ],
                    )
                ),
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [{"steps": 0, "name": "show", "arguments": {"camera": "head"}}],
                    )
                ),
                Decision(finish={"status": "completed"}),
            ],
            delay_polls=2,
        )
        config = {**DEFAULTS, "tools": {**DEFAULTS["tools"], "get_info": True}}
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(bridge, gateway, config, EventLog(), skills_dir=Path(tmp))
            with redirect_stdout(io.StringIO()):
                result = harness.run_task("测试按需 get_info")

        self.assertTrue(result["success"])
        self.assertEqual(result["plan"], ())
        # Startup called get_info("all"); round 1 called get_info("state"); round 2+ did NOT auto-call get_info!
        get_info_calls = [args for name, args in bridge.calls if name == "get_info"]
        self.assertEqual([c["scope"] for c in get_info_calls], ["all", "state", "state"])
        self.assertEqual([c["task_id"] for c in get_info_calls], [None, "task-1", "task-1"])
        # Verify flat orthogonal IDs across batches: call_id=1 (move, b1, s0), call_id=2 (get_info, b1, s1), call_id=3 (show, b2, s0)
        action_call = [args for name, args in bridge.calls if name == "execute_actions"][0]
        self.assertEqual(action_call["call_ids"], [1])
        self.assertEqual(action_call["batch_id"], 1)
        self.assertEqual(action_call["step"], 0)
        self.assertEqual(get_info_calls[2]["call_id"], 2)
        self.assertEqual(get_info_calls[2]["batch_id"], 1)
        self.assertEqual(get_info_calls[2]["step"], 1)
        explicit_show = [args for name, args in bridge.calls if name == "show"][-1]
        self.assertEqual(explicit_show["call_id"], 3)
        self.assertEqual(explicit_show["batch_id"], 2)
        self.assertEqual(explicit_show["step"], 0)
        # Round 1 had initial state; rounds 2 & 3 had no auto-injected state.
        self.assertTrue(gateway.seen_contexts[0]["has_state"])
        self.assertFalse(gateway.seen_contexts[1]["has_state"])
        self.assertFalse(gateway.seen_contexts[2]["has_state"])
        # Feedback uses flat call_id and step (no index or multi-layer path string)
        first_fb = gateway.seen_contexts[1]["turns"][0].result["feedback"]
        self.assertEqual([(f["call_id"], f["step"], f["name"]) for f in first_fb], [(1, 0, "move"), (2, 1, "get_info")])
        self.assertGreaterEqual(bridge.idle_ticks, 4)

    def test_optional_update_plan_is_harness_local_and_never_hits_bridge(self):
        bridge = FakeRobotBridge(arms=("main",))
        gateway = ScriptedGateway(
            [
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [
                            {
                                "steps": 0,
                                "name": "update_plan",
                                "arguments": {
                                    "items": [
                                        {"goal": "定位方块", "status": "in_progress"},
                                        {"goal": "移动到上方", "status": "pending"},
                                    ]
                                },
                            },
                            {"steps": 0, "name": "show", "arguments": {}},
                        ],
                    )
                ),
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [
                            {
                                "steps": 0,
                                "name": "update_plan",
                                "arguments": {
                                    "items": [
                                        {"goal": "定位方块", "status": "completed"},
                                        {"goal": "移动到上方", "status": "completed"},
                                    ]
                                },
                            }
                        ],
                    )
                ),
                Decision(finish={"status": "completed", "message": "ok"}),
            ]
        )
        config = {**DEFAULTS, "tools": {**DEFAULTS["tools"], "update_plan": True}}
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(bridge, gateway, config, EventLog(), skills_dir=Path(tmp))
            self.assertIn("update_plan", harness.tool_suite.specs)
            before_calls = len(bridge.calls)
            with redirect_stdout(io.StringIO()):
                result = harness.run_task("复杂多步任务")
        self.assertTrue(result["success"])
        self.assertEqual(
            result["plan"],
            (
                {"goal": "定位方块", "status": "completed"},
                {"goal": "移动到上方", "status": "completed"},
            ),
        )
        self.assertEqual(result["actions_executed"], 0)
        called_tools = [name for name, _ in bridge.calls[before_calls:]]
        self.assertNotIn("update_plan", called_tools)
        # Round 2 saw updated plan in context; round 3 saw completed plan
        self.assertEqual(gateway.seen_contexts[1]["plan"][0]["status"], "in_progress")
        self.assertEqual(gateway.seen_contexts[2]["plan"][1]["status"], "completed")

    def test_backend_without_get_info_and_single_arm_works_gracefully(self):
        bridge = FakeRobotBridge(arms=("main",), cameras=("cam0",), supports_get_info=False)
        gateway = ScriptedGateway(
            [
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [
                            {"steps": 0, "name": "show", "arguments": {}},
                            {"steps": 1, "name": "move", "arguments": {"position_m": [0.2, 0.3, 0.8]}},
                            {"steps": 2, "name": "grip", "arguments": {"opening_m": 0.02}},
                        ],
                    )
                ),
                Decision(finish={"status": "completed", "message": "ok"}),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(bridge, gateway, DEFAULTS, EventLog(), skills_dir=Path(tmp))
            self.assertNotIn("get_info", harness.tool_suite.specs)
            self.assertEqual(
                set(harness.tool_suite.specs),
                {"show", "locate", "move", "grip", "wait"},
            )
            with redirect_stdout(io.StringIO()):
                result = harness.run_task("无 get_info 后端任务")
        self.assertTrue(result["success"])
        self.assertEqual(result["actions_executed"], 2)

    def test_edit_skill_is_purely_harness_local_and_never_hits_bridge(self):
        bridge = FakeRobotBridge(arms=("main",))
        gateway = ScriptedGateway(
            [
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [
                            {
                                "steps": 0,
                                "name": "edit_skill",
                                "arguments": {"operation": "write", "name": "grasp-tip", "content": "# Tip\nClose slowly."},
                            }
                        ],
                    )
                ),
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [{"steps": 0, "name": "edit_skill", "arguments": {"operation": "delete", "name": "grasp-tip"}}],
                    )
                ),
                Decision(finish={"status": "completed", "message": "done"}),
            ]
        )
        config = {**DEFAULTS, "tools": {**DEFAULTS["tools"], "edit_skill": True}}
        with tempfile.TemporaryDirectory() as tmp:
            skill_dir = Path(tmp)
            harness = Harness(bridge, gateway, config, EventLog(), skills_dir=skill_dir)
            before_calls = len(bridge.calls)
            with redirect_stdout(io.StringIO()):
                result = harness.run_task("测试 skill")
            self.assertTrue(result["success"])
            self.assertIn("grasp-tip", gateway.seen_contexts[1]["skills"])
            self.assertNotIn("grasp-tip", gateway.seen_contexts[2]["skills"])
            self.assertFalse((skill_dir / "grasp-tip.md").exists())
            called_tools = [name for name, _ in bridge.calls[before_calls:]]
            self.assertNotIn("edit_skill", called_tools)

    def test_measure_tool_registration_validation_annotation_and_dynamic_history(self):
        from harness.gateway import main_history

        bridge = FakeRobotBridge(arms=("main",), cameras=("head", "wrist"), supports_measure=True)
        gateway = ScriptedGateway(
            [
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [
                            {
                                "steps": 0,
                                "name": "measure",
                                "arguments": {
                                    "points": [{"xy": [0.5, 0.5], "label": "center"}],
                                },
                            }
                        ],
                    )
                ),
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [
                            {
                                "steps": 0,
                                "name": "measure",
                                "arguments": {"points": [{"xy": [1.5, 0.2]}]},
                            }
                        ],
                    )
                ),
                Decision(finish={"status": "completed", "message": "done"}),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            disabled = {**DEFAULTS, "tools": {**DEFAULTS["tools"], "measure": False}}
            harness_off = Harness(bridge, gateway, disabled, EventLog(), skills_dir=Path(tmp))
            self.assertNotIn("measure", harness_off.tool_suite.specs)

            harness = Harness(bridge, gateway, DEFAULTS, EventLog(), skills_dir=Path(tmp))
            self.assertIn("measure", harness.tool_suite.specs)
            prompt_json = build_system_prompt(harness.static_info, harness.tool_specs, full_context=True, action_mode="json")
            self.assertIn("`measure(", prompt_json)
            self.assertIn("annotate?:bool=false", prompt_json)
            self.assertIn("`annotate` defaults to false; do not enable unless necessary", prompt_json)
            prompt_code = build_system_prompt(harness.static_info, harness.tool_specs, full_context=True, action_mode="tool_calling")
            self.assertIn("annotate=False", prompt_code)
            self.assertIn("`annotate` defaults to False; do not enable unless necessary", prompt_code)
            with redirect_stdout(io.StringIO()):
                result = harness.run_task("测量中心点")

        self.assertTrue(result["success"])
        turns = gateway.seen_contexts[2]["turns"]
        self.assertEqual(turns[0].result["status"], "ok")
        report = turns[0].result["feedback"][0]
        self.assertEqual(report["name"], "measure")
        self.assertNotIn("annotated", report)
        pt0 = report["points"][0]
        self.assertEqual(pt0["label"], "center")
        self.assertNotIn("index", pt0)
        self.assertNotIn("xy", pt0)
        self.assertNotIn("status", pt0)
        self.assertEqual(pt0["position_m"], [0.1235, 0.25, 0.785])
        self.assertEqual(pt0["depth_m"], 0.6543)
        self.assertEqual(pt0["normal_world"], [0, 0, 1.0])
        # Default annotate=False omits the annotated image
        self.assertEqual(turns[0].images, ())
        # Out-of-range xy (> 1.0) is rejected by harness schema validation before hitting bridge
        self.assertEqual(turns[1].result["status"], "error")
        self.assertEqual(turns[1].result["code"], "invalid_arguments")

        # Dynamic-mode history keeps non-annotated default measure image list empty
        projected = list(main_history(turns, "head"))
        self.assertEqual(projected[0][3], [])

    def test_measure_vectors_parallel_with_points_and_strict_2d_validation(self):
        bridge = FakeRobotBridge(arms=("main",), cameras=("head", "wrist"), supports_measure=True)
        gateway = ScriptedGateway(
            [
                # 1. Vectors only
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [
                            {
                                "steps": 0,
                                "name": "measure",
                                "arguments": {
                                    "vectors": [
                                        {"point1": [0.25, 0.5], "point2": [0.75, 0.5], "label": "span_x"}
                                    ],
                                    "annotate": False,
                                },
                            }
                        ],
                    )
                ),
                # 2. Both points and vectors together
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [
                            {
                                "steps": 0,
                                "name": "measure",
                                "arguments": {
                                    "points": [{"xy": [0.5, 0.5], "label": "mid"}],
                                    "vectors": [
                                        {"point1": [0.5, 0.25], "point2": [0.5, 0.75], "label": "span_y"}
                                    ],
                                    "annotate": True,
                                },
                            }
                        ],
                    )
                ),
                # 3. Empty arguments (neither points nor vectors) -> rejected before bridge
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [{"steps": 0, "name": "measure", "arguments": {"camera": "head"}}],
                    )
                ),
                # 4. 3D coordinates in point1 -> rejected by schema (2D normalized only)
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [
                            {
                                "steps": 0,
                                "name": "measure",
                                "arguments": {
                                    "vectors": [{"point1": [0.1, 0.2, 0.3], "point2": [0.5, 0.5]}]
                                },
                            }
                        ],
                    )
                ),
                Decision(finish={"status": "completed", "message": "done"}),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(bridge, gateway, DEFAULTS, EventLog(), skills_dir=Path(tmp))
            with redirect_stdout(io.StringIO()):
                result = harness.run_task("测试 measure 向量与单点并列")

        self.assertTrue(result["success"])
        turns = gateway.seen_contexts[4]["turns"]

        # Turn 0: vectors only (no points key, exact length/direction/angles quantized, no redundant echo fields)
        self.assertEqual(turns[0].result["status"], "ok")
        fb0 = turns[0].result["feedback"][0]
        self.assertNotIn("points", fb0)
        self.assertNotIn("annotated", fb0)
        self.assertIn("vectors", fb0)
        vec0 = fb0["vectors"][0]
        self.assertNotIn("status", vec0)
        self.assertNotIn("index", vec0)
        self.assertNotIn("point1", vec0)
        self.assertNotIn("point2", vec0)
        self.assertEqual(vec0["label"], "span_x")
        self.assertIn("point1_position_m", vec0)
        self.assertIn("point2_position_m", vec0)
        self.assertEqual(vec0["delta_m"], [0.2, 0, 0.1])
        self.assertAlmostEqual(vec0["length_m"], 0.2236, places=4)
        self.assertEqual(vec0["direction_world"], [0.8944, 0, 0.4472])
        self.assertEqual(vec0["yaw_deg"], 0)
        self.assertAlmostEqual(vec0["elevation_deg"], 26.57, places=2)
        self.assertEqual(turns[0].images, ())

        # Turn 1: combined points + vectors with annotation (dynamic history still aligns annotated image)
        self.assertEqual(turns[1].result["status"], "ok")
        fb1 = turns[1].result["feedback"][0]
        self.assertEqual(len(fb1["points"]), 1)
        self.assertEqual(len(fb1["vectors"]), 1)
        self.assertNotIn("annotated", fb1)
        self.assertEqual(turns[1].images, (JPEG_B,))
        vec1 = fb1["vectors"][0]
        self.assertEqual(vec1["delta_m"], [0, 0.2, 0])
        self.assertEqual(vec1["length_m"], 0.2)
        self.assertEqual(vec1["direction_world"], [0, 1.0, 0])
        self.assertEqual(vec1["yaw_deg"], 90.0)
        self.assertEqual(vec1["elevation_deg"], 0)
        projected = list(main_history(turns[:2], "head"))
        self.assertEqual(projected[0][3], [])
        self.assertEqual(projected[1][3], [JPEG_B])

        # Turn 2 & Turn 3: rejected at harness validation before hitting bridge
        self.assertEqual(turns[2].result["status"], "error")
        self.assertEqual(turns[2].result["code"], "invalid_arguments")
        self.assertEqual(turns[3].result["status"], "error")
        self.assertEqual(turns[3].result["code"], "invalid_arguments")
        measure_calls = [args for name, args in bridge.calls if name == "measure"]
        self.assertEqual(len(measure_calls), 2)


    def test_same_step_show_and_locate_trigger_backend_shared_snapshot_and_dual_arm_batch(self):
        bridge = FakeRobotBridge(arms=("left", "right"))
        gateway = ScriptedGateway(
            [
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [
                            {"steps": 0, "name": "show", "arguments": {"camera": "head"}},
                            {"steps": 0, "name": "locate", "arguments": {"query": "方块", "camera": "head"}},
                            {"steps": 1, "name": "move", "arguments": {"arm": "left", "position_m": [-0.1, 0.3, 0.9]}},
                            {"steps": 1, "name": "move", "arguments": {"arm": "right", "position_m": [0.1, 0.3, 0.9]}},
                        ],
                    )
                ),
                Decision(finish={"status": "completed", "message": "done"}),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(bridge, gateway, DEFAULTS, EventLog(), skills_dir=Path(tmp))
            self.assertNotIn("snapshot_id", harness.tool_specs["locate"].schema["properties"])
            with redirect_stdout(io.StringIO()):
                result = harness.run_task("同一步共享快照与双臂并发")
        self.assertTrue(result["success"])
        self.assertEqual(bridge.step_begins, [(1, 0, True), (1, 1, False)])
        locate_call = [args for name, args in bridge.calls if name == "locate"][0]
        self.assertEqual(locate_call["query"], "方块")
        self.assertEqual(locate_call["camera"], "head")
        action_batches = [args["tools"] for name, args in bridge.calls if name == "execute_actions"]
        self.assertEqual(len(action_batches), 1)
        self.assertEqual(len(action_batches[0]), 2)

    def test_warnings_abort_remaining_steps_and_user_guidance_soft_interrupts(self):
        bridge = FakeRobotBridge(arms=("left", "right"))
        bridge.next_action_warnings.append({"code": "object_dropped", "arm": "left", "message": "物体滑落"})
        gateway = ScriptedGateway(
            [
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [
                            {"steps": 0, "name": "move", "arguments": {"arm": "left", "position_m": [-0.1, 0.3, 0.9]}},
                            {"steps": 1, "name": "move", "arguments": {"arm": "left", "position_m": [-0.1, 0.3, 1.0]}},
                        ],
                    )
                ),
                Decision(finish={"status": "completed", "message": "done"}),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(bridge, gateway, DEFAULTS, EventLog(), skills_dir=Path(tmp))
            with redirect_stdout(io.StringIO()):
                result = harness.run_task("警告中止测试")
        self.assertTrue(result["success"])
        action_batches = [args for name, args in bridge.calls if name == "execute_actions"]
        self.assertEqual(len(action_batches), 1)

    def test_control_fault_triggers_emergency_stop_and_requires_restart(self):
        bridge = FakeRobotBridge(arms=("left", "right"))
        bridge.fail_next_action = BridgeControlFault("碰撞保护触发")
        gateway = ScriptedGateway(
            [
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [{"steps": 0, "name": "move", "arguments": {"arm": "left", "position_m": [0.0, 0.3, 0.9]}}],
                    )
                ),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(bridge, gateway, DEFAULTS, EventLog(), skills_dir=Path(tmp))
            with redirect_stdout(io.StringIO()):
                result = harness.run_task("故障处理测试")
        self.assertFalse(result["success"])
        self.assertTrue(result["requires_restart"])
        self.assertEqual(result["status"], "failed")

    def test_completed_ends_immediately_and_end_task_evaluation_grades_result(self):
        bridge = FakeRobotBridge(arms=("main",), supports_evaluation=True)
        bridge.evaluation_result = {"truth_success": False, "placements": []}
        gateway = ScriptedGateway(
            [
                Decision(finish={"status": "completed"}),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(bridge, gateway, DEFAULTS, EventLog(), skills_dir=Path(tmp))
            with redirect_stdout(io.StringIO()):
                result = harness.run_task("物理评估终评")
        self.assertEqual(result["model_rounds"], 1)
        self.assertFalse(result["success"])
        self.assertEqual(result["reason"], "总任务物理评估未通过")

    def test_config_tool_switches_hide_optional_tools_and_keep_skills_readonly(self):
        bridge = FakeRobotBridge(arms=("left", "right"))
        config = {
            **DEFAULTS,
            "tools": {
                "get_info": False,
                "wait": False,
                "update_plan": False,
                "edit_skill": False,
            },
        }
        gateway = ScriptedGateway(
            [
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(batch_id, [{"steps": 0, "name": "update_plan", "arguments": {"items": []}}])
                ),
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [{"steps": 0, "name": "edit_skill", "arguments": {"operation": "delete", "name": "readonly-tip"}}],
                    )
                ),
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(batch_id, [{"steps": 0, "name": "show", "arguments": {}}])
                ),
                Decision(finish={"status": "completed"}),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            skill_dir = Path(tmp)
            (skill_dir / "readonly-tip.md").write_text("# Tip\nVerify grasp.\n", encoding="utf-8")
            harness = Harness(bridge, gateway, config, EventLog(), skills_dir=skill_dir)
            self.assertEqual(set(harness.tool_suite.specs), {"show", "locate", "move", "grip"})
            prompt = build_system_prompt(harness.static_info, harness.tool_specs, full_context=True, action_mode="json")
            self.assertNotIn("get_info", prompt)
            self.assertNotIn("update_plan", prompt)
            self.assertNotIn("edit_skill", prompt)
            with redirect_stdout(io.StringIO()):
                result = harness.run_task("工具开关测试")
            # Skill file remains untouched on disk even though model attempted edit_skill.
            self.assertTrue((skill_dir / "readonly-tip.md").exists())

        self.assertTrue(result["success"])
        # Startup static info, round-0 state, and read-only skills are still provided to the model.
        self.assertTrue(gateway.seen_contexts[0]["has_state"])
        self.assertEqual(gateway.seen_contexts[0]["skills"], {"readonly-tip": "# Tip\nVerify grasp.\n"})
        # Disabled update_plan and edit_skill were rejected locally as unknown_tool.
        self.assertEqual(gateway.seen_contexts[1]["turns"][0].result["code"], "unknown_tool")
        self.assertEqual(gateway.seen_contexts[2]["turns"][1].result["code"], "unknown_tool")

    def test_run_task_records_duration_until_model_verdict_and_formats_cli_output(self):
        from unittest.mock import patch

        clock = [100.0]

        def fake_monotonic():
            return clock[0]

        class SlowEndBridge(FakeRobotBridge):
            def end_task(self, task_id):
                clock[0] += 50.0  # Post-verdict cleanup must not inflate task duration
                return super().end_task(task_id)

        def decide_after_work(_batch_id, _ctx):
            clock[0] += 194.2  # 3m14s
            return Decision(finish={"status": "completed"})

        bridge = SlowEndBridge(arms=("main",))
        gateway = ScriptedGateway([decide_after_work])
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            with patch("harness.episode.time.monotonic", side_effect=fake_monotonic):
                harness = Harness(bridge, gateway, DEFAULTS, EventLog(), skills_dir=Path(tmp))
                with redirect_stdout(buf):
                    result = harness.run_task("计时测试")

        self.assertEqual(result["duration_s"], 194)
        self.assertAlmostEqual(result["elapsed_s"], 194.2, places=3)
        self.assertIn("task-1 · completed · 3m14s", buf.getvalue())

    def test_debug_mode_logs_all_tool_calls_receipts_and_visualizes_measure_points(self):
        from PIL import Image

        buf_img = io.BytesIO()
        Image.new("RGB", (320, 240), (40, 60, 80)).save(buf_img, format="JPEG")
        real_jpeg = buf_img.getvalue()

        class RealJpegBridge(FakeRobotBridge):
            def show(self, camera=None, *, call_id=None, batch_id=None, step=None, task_id=None):
                cam = camera or self.default_camera or "cam0"
                self.calls.append(("show", {"camera": cam, "call_id": call_id}))
                return ToolResult({"status": "ok", "camera": cam}, images=(real_jpeg,))

        class ReasoningTokenGateway(ScriptedGateway):
            def decide(self, context, tool_specs):
                pending = super().decide(context, tool_specs)

                def poll_with_reasoning():
                    return ModelReply(
                        pending.value,
                        0.01,
                        1,
                        {
                            "prompt_tokens": 50,
                            "completion_tokens": 90,
                            "total_tokens": 140,
                            "completion_tokens_details": {"reasoning_tokens": 70},
                        },
                        None,
                        thinking="",
                    )

                pending.poll = poll_with_reasoning
                return pending

        bridge = RealJpegBridge(arms=("left", "right"), supports_measure=True)
        gateway = ReasoningTokenGateway(
            [
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [
                            {
                                "steps": 0,
                                "name": "measure",
                                "arguments": {
                                    "camera": "head",
                                    "points": [
                                        {"xy": [0.25, 0.5], "label": "rim_left"},
                                        {"xy": [0.75, 0.5], "label": "rim_right"},
                                    ],
                                    "vectors": [
                                        {"point1": [0.25, 0.5], "point2": [0.75, 0.5], "label": "rim_span"},
                                    ],
                                    "annotate": False,
                                },
                            },
                            {
                                "steps": 1,
                                "name": "move",
                                "arguments": {"arm": "left", "position_m": [0.12346, 0.25, 0.85]},
                            },
                        ],
                    )
                ),
                Decision(finish={"status": "completed"}),
            ]
        )

        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            debug_dir = Path(tmp) / "debug_measure"
            harness = Harness(
                bridge,
                gateway,
                DEFAULTS,
                EventLog(debug=True),
                skills_dir=Path(tmp) / "skills",
                debug=True,
                debug_dir=debug_dir,
            )
            with redirect_stdout(out):
                result = harness.run_task("调试 measure 可视化")

            saved_files = sorted(p.name for p in debug_dir.glob("*.jpg"))
            self.assertIn("latest.jpg", saved_files)
            self.assertEqual(len(saved_files), 2)
            with Image.open(debug_dir / "latest.jpg") as vis:
                self.assertEqual(vis.width, 320)
                self.assertGreater(vis.height, 240)  # includes bottom legend strip

        self.assertTrue(result["success"])
        # Model requested annotate=False, so debug visualization must NOT inject images into the model's Turn.
        turn0 = gateway.seen_contexts[1]["turns"][0]
        self.assertEqual(turn0.images, ())
        measure_fb = turn0.result["feedback"][0]
        self.assertNotIn("annotated", measure_fb)

        text = out.getvalue()
        self.assertIn("[DEBUG] 思考 · 模型消耗了 70 reasoning_tokens", text)
        self.assertIn("[DEBUG] 调用 · measure · id=1 · batch=1 · step=0", text)
        self.assertIn('"rim_left"', text)
        self.assertIn("[DEBUG] 回执 · measure · id=1", text)
        self.assertIn("[DEBUG] measure 点位可视化 ·", text)
        self.assertIn("rim_span", text)
        self.assertIn("yaw=", text)
        self.assertIn("[DEBUG] 调用 · move · id=2 · batch=1 · step=1", text)
        self.assertIn("[DEBUG] 回执 · move · id=2", text)

    def test_show_grid_overlay_wait_tool_and_move_extensions(self):
        from PIL import Image

        buf_img = io.BytesIO()
        Image.new("RGB", (320, 240), (45, 70, 95)).save(buf_img, format="JPEG")
        raw_jpeg = buf_img.getvalue()

        class RealJpegBridge(FakeRobotBridge):
            def show(self, camera=None, *, call_id=None, batch_id=None, step=None, task_id=None):
                cam = camera or self.default_camera or "cam0"
                self.calls.append(("show", {"camera": cam, "call_id": call_id}))
                return ToolResult({"status": "ok", "camera": cam}, images=(raw_jpeg,))

        bridge = RealJpegBridge(arms=("left", "right"), supports_measure=True)
        gateway = ScriptedGateway(
            [
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [
                            {"steps": 0, "name": "show", "arguments": {"camera": "head", "grid": True}},
                            {
                                "steps": 1,
                                "name": "move",
                                "arguments": {
                                    "arm": "left",
                                    "relative_translation": {"frame": "tcp", "delta_m": [0.0, 0.0, 0.03]},
                                    "speed_scale": 0.4,
                                },
                            },
                            {"steps": 2, "name": "wait", "arguments": {"seconds": 0.5}},
                        ],
                    )
                ),
                lambda batch_id, _ctx: Decision(
                    batch=ToolBatch(
                        batch_id,
                        [{"steps": 0, "name": "wait", "arguments": {"seconds": 30.0}}],
                    )
                ),
                Decision(finish={"status": "completed"}),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(bridge, gateway, DEFAULTS, EventLog(), skills_dir=Path(tmp))
            with redirect_stdout(io.StringIO()):
                result = harness.run_task("测试网格与运动扩展")

        self.assertTrue(result["success"])
        turns = gateway.seen_contexts[2]["turns"]
        fb = turns[0].result["feedback"]
        self.assertTrue(fb[0]["grid"])
        self.assertEqual(len(turns[0].images), 1)
        self.assertNotEqual(turns[0].images[0], raw_jpeg)  # grid was overlaid onto JPEG
        self.assertEqual(fb[2]["name"], "wait")
        self.assertEqual(fb[2]["waited_s"], 0.5)
        self.assertIn("state", fb[2])
        # wait > 10s rejected by schema validation
        self.assertEqual(turns[1].result["status"], "error")
        self.assertEqual(turns[1].result["code"], "invalid_arguments")

    def test_run_session_disables_update_plan_and_edit_skill_in_non_interactive_or_once_mode(self):
        from harness.session import run_session

        bridge = FakeRobotBridge(arms=("main",))
        cfg = {
            **DEFAULTS,
            "tools": {
                **DEFAULTS["tools"],
                "update_plan": True,
                "edit_skill": True,
            },
        }
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = run_session(cfg, bridge=bridge, demo=True, once=True, initial_task="查看桌面")
        self.assertTrue(res["success"])
        self.assertIn("update_plan", buf.getvalue())
        self.assertIn("edit_skill", buf.getvalue())
        # Caller config dict is never mutated
        self.assertTrue(cfg["tools"]["update_plan"])
        self.assertTrue(cfg["tools"]["edit_skill"])

    def test_compact_tool_feedback_removes_redundancy_while_preserving_actionable_fields(self):
        from bridge.protocol import compact_tool_feedback

        pose_target = {"position_m": [0.1, 0.2, 0.85], "euler_deg": [180.0, 0.0, 0.0]}
        pose_planned = {"position_m": [0.105, 0.2, 0.85], "euler_deg": [180.0, 0.0, 2.0]}
        pose_actual = {"position_m": [0.1051, 0.2, 0.85], "euler_deg": [180.0, 0.0, 2.1]}
        contact = {"status": "bilateral_contact", "forces_n": {"left": 3.2, "right": 3.1}}

        # 1. Clean move (including half_turn note) stays compact without dumping error diagnostics
        clean = compact_tool_feedback(
            "move",
            {
                "status": "ok",
                "actual": pose_actual,
                "target": pose_target,
                "planned": pose_target,
                "path": "line",
                "reached": True,
                "executed": "full",
                "steps_used": 240,
                "position_error_m": 0.0001,
                "rotation_error_deg": 0.05,
                "orientation_error_deg": 0.05,
                "note": "空夹爪绕接近轴转 180°，交换两指方向",
                "contact": {"status": "no_contact", "forces_n": {"left": 0.0, "right": 0.0}},
                "warnings": [],
            },
        )
        self.assertEqual(
            clean,
            {
                "status": "ok",
                "actual": pose_actual,
                "path": "line",
                "note": "空夹爪绕接近轴转 180°，交换两指方向",
            },
        )

        # 2. Approximate move preserves target, distinct planned, actual, errors, approximate, note, contact
        approx = compact_tool_feedback(
            "move",
            {
                "status": "ok",
                "actual": pose_actual,
                "target": pose_target,
                "planned": pose_planned,
                "path": "line",
                "reached": False,
                "executed": "full",
                "steps_used": 310,
                "position_error_m": 0.012,
                "rotation_error_deg": 2.1,
                "orientation_error_deg": 0.1,
                "approximate": True,
                "note": "采用近似位姿，偏差 12.0 mm / 2.0°",
                "contact": contact,
            },
        )
        self.assertEqual(approx["target"], pose_target)
        self.assertEqual(approx["planned"], pose_planned)
        self.assertEqual(approx["actual"], pose_actual)
        self.assertEqual(approx["position_error_m"], 0.012)
        self.assertEqual(approx["rotation_error_deg"], 2.1)
        self.assertEqual(approx["orientation_error_deg"], 0.1)
        self.assertIs(approx["reached"], False)
        self.assertIs(approx["approximate"], True)
        self.assertEqual(approx["contact"], contact)
        self.assertNotIn("steps_used", approx)
        self.assertNotIn("executed", approx)

        # 3. Planning failure (executed="none") strips duplicate ik_error, null path/planned, steps_used, recoverable
        ik_fail = compact_tool_feedback(
            "move",
            {
                "status": "error",
                "code": "ik_unreachable",
                "message": "终点位姿的多种子 IK 未找到解",
                "ik_error": "终点位姿的多种子 IK 未找到解",
                "executed": "none",
                "recoverable": True,
                "actual": pose_actual,
                "target": pose_target,
                "planned": None,
                "path": None,
                "reached": False,
                "steps_used": 0,
                "position_error_m": 0.25,
                "rotation_error_deg": 45.0,
                "alternatives": [{**pose_planned, "path": "line"}],
            },
        )
        self.assertEqual(
            ik_fail,
            {
                "status": "error",
                "code": "ik_unreachable",
                "message": "终点位姿的多种子 IK 未找到解",
                "executed": "none",
                "actual": pose_actual,
                "target": pose_target,
                "alternatives": [{**pose_planned, "path": "line"}],
            },
        )

        # 4. Partial execution failure strips duplicate blocked & identical planned/orientation_error_deg
        partial_fail = compact_tool_feedback(
            "move",
            {
                "status": "error",
                "code": "tracking_error",
                "message": "TCP 未在期限内到达目标并稳定",
                "blocked": "TCP 未在期限内到达目标并稳定",
                "executed": "partial",
                "recoverable": True,
                "actual": pose_actual,
                "target": pose_target,
                "planned": pose_target,
                "path": "line",
                "reached": False,
                "steps_used": 500,
                "position_error_m": 0.018,
                "rotation_error_deg": 3.4,
                "orientation_error_deg": 3.4,
            },
        )
        self.assertEqual(
            partial_fail,
            {
                "status": "error",
                "code": "tracking_error",
                "message": "TCP 未在期限内到达目标并稳定",
                "executed": "partial",
                "actual": pose_actual,
                "target": pose_target,
                "path": "line",
                "position_error_m": 0.018,
                "rotation_error_deg": 3.4,
            },
        )

        # 4b. Peer actions aborted by a concurrent step fault stay compact while retaining measured state
        aborted_move = compact_tool_feedback(
            "move",
            {
                "status": "aborted",
                "executed": "partial",
                "actual": pose_actual,
                "contact": {"status": "no_contact", "forces_n": {"left": 0.0, "right": 0.0}},
            },
        )
        self.assertEqual(aborted_move, {"status": "aborted", "executed": "partial", "actual": pose_actual})
        aborted_grip = compact_tool_feedback(
            "grip",
            {
                "status": "aborted",
                "executed": "partial",
                "measured_opening_m": 0.042,
                "drive_target_opening_m": 0.01,
                "contact": contact,
            },
        )
        self.assertEqual(
            aborted_grip,
            {
                "status": "aborted",
                "executed": "partial",
                "measured_opening_m": 0.042,
                "drive_target_opening_m": 0.01,
                "contact": contact,
            },
        )

        # 5. locate not_found omits empty objects and empty unresolved/warnings
        loc_nf = compact_tool_feedback(
            "locate",
            {"status": "not_found", "camera": "head", "objects": [], "unresolved": [], "warnings": []},
        )
        self.assertEqual(loc_nf, {"status": "not_found", "camera": "head"})

        # 6. measure partial keeps unlabeled index, error statuses, and valid endpoint coords without nulls or echoes
        meas_partial = compact_tool_feedback(
            "measure",
            {
                "status": "partial",
                "camera": "head",
                "annotated": True,
                "points": [
                    {"index": 0, "xy": [0.2, 0.3], "status": "ok", "position_m": [0.1, 0.2, 0.8], "depth_m": 0.6},
                    {"index": 1, "label": "bad_pt", "xy": [0.9, 0.9], "status": "invalid_depth", "position_m": None},
                ],
                "vectors": [
                    {
                        "index": 0,
                        "point1": [0.1, 0.1],
                        "point2": [0.1, 0.1],
                        "status": "degenerate",
                        "point1_position_m": [0.1, 0.2, 0.8],
                        "point2_position_m": [0.1, 0.2, 0.8],
                        "delta_m": [0.0, 0.0, 0.0],
                        "length_m": 0.0,
                    },
                    {
                        "index": 1,
                        "label": "half_valid",
                        "point1": [0.2, 0.2],
                        "point2": [0.9, 0.9],
                        "status": "invalid_depth",
                        "point1_position_m": [0.1, 0.2, 0.8],
                        "point2_position_m": None,
                    },
                ],
                "warnings": [],
            },
        )
        self.assertEqual(
            meas_partial,
            {
                "status": "partial",
                "camera": "head",
                "points": [
                    {"index": 0, "position_m": [0.1, 0.2, 0.8], "depth_m": 0.6},
                    {"label": "bad_pt", "status": "invalid_depth"},
                ],
                "vectors": [
                    {
                        "index": 0,
                        "status": "degenerate",
                        "point1_position_m": [0.1, 0.2, 0.8],
                        "point2_position_m": [0.1, 0.2, 0.8],
                        "length_m": 0.0,
                    },
                    {
                        "label": "half_valid",
                        "status": "invalid_depth",
                        "point1_position_m": [0.1, 0.2, 0.8],
                    },
                ],
            },
        )

    def test_async_warnings_are_stored_as_structured_objects_without_double_escaping(self):
        from harness.config import PROVIDER_DEFAULTS
        from harness.gateway import ModelGateway

        bridge = FakeRobotBridge(arms=("left", "right"))
        bridge.pending_warnings.append({"code": "object_dropped", "arm": "left", "message": "物体滑落"})
        gateway = ScriptedGateway([Decision(finish={"status": "completed"})])
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(bridge, gateway, DEFAULTS, EventLog(), skills_dir=Path(tmp))
            with redirect_stdout(io.StringIO()):
                result = harness.run_task("异步警告结构化测试")
        self.assertTrue(result["success"])
        errors = gateway.seen_contexts[0]["errors"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0][1], {"warnings": [{"code": "object_dropped", "arm": "left", "message": "物体滑落"}]})

        provider = {
            **PROVIDER_DEFAULTS,
            "base_url": "https://api.example.com/v1",
            "api_key": "sk-test",
            "model": "test-main",
        }
        ctx = {
            "task_id": "t1",
            "task": "测试",
            "static_info": bridge.get_info("static").payload["static"],
            "plan": [],
            "turns": [],
            "errors": errors,
        }
        for mode in ("full", "dynamic"):
            gw = ModelGateway(provider, context_mode=mode, action_mode="json")
            try:
                body = gw.build_main(ctx, harness.tool_specs)
                user_msgs = [m for m in body["messages"] if m["role"] == "user"]
                if mode == "full":
                    parsed = json.loads(user_msgs[0]["content"][0]["text"])
                    self.assertIsInstance(parsed["errors"][0], dict)
                    self.assertEqual(parsed["errors"][0]["warnings"][0]["code"], "object_dropped")
                else:
                    parsed = json.loads(user_msgs[-1]["content"][0]["text"])
                    self.assertEqual(parsed["warnings"][0]["code"], "object_dropped")
            finally:
                gw.close()


if __name__ == "__main__":
    unittest.main()
