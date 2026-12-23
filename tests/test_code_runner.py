"""Unit tests for the persistent restricted Python `CodeRunner` and `robo` SDK."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import unittest

import numpy as np

from bridge.base import RobotBridge
from bridge.protocol import ToolResult
from harness.code_runner import (
    CodeRunner,
    MAX_STDOUT_CHARS,
    align_tcp_rot,
    axis_angle_rot,
    euler_to_rot,
    rot_to_euler,
)
from harness.events import EventLog
from harness.loop import task_context
from harness.tools import HarnessToolSuite
from sim.geometry import euler_matrix, matrix_euler


class FakeCodeBridge(RobotBridge):
    """Lightweight dual-arm RobotBridge recording snapshot steps and action batches."""

    supports_get_info = True
    supports_locate = True
    supports_measure = True
    supports_wait = True

    def __init__(self):
        self.step_log: list[tuple[str, object]] = []
        self.action_batches: list[list[tuple[str, dict]]] = []
        self.fail_next_move = False
        self.warn_next_move = False
        self.move_calls = 0

    def get_info(self, scope="all", *, call_id=None, batch_id=None, step=None, task_id=None):
        static = {
            "backend": "fake",
            "scene": "bench",
            "robot": "dual_fake",
            "default_camera": "cam_head",
            "arms": {
                "left": {
                    "opening_range_m": [0.0, 0.08],
                    "workspace_min_m": [-0.5, 0.0, 0.75],
                    "workspace_max_m": [0.5, 0.7, 1.25],
                    "approach_axis_tcp": [0.0, 0.0, 1.0],
                    "closing_axis_tcp": [0.0, 1.0, 0.0],
                },
                "right": {
                    "opening_range_m": [0.0, 0.08],
                    "workspace_min_m": [-0.5, 0.0, 0.75],
                    "workspace_max_m": [0.5, 0.7, 1.25],
                    "approach_axis_tcp": [0.0, 0.0, 1.0],
                    "closing_axis_tcp": [0.0, 1.0, 0.0],
                },
            },
            "cameras": {"cam_head": {"role": "main"}},
        }
        state = {
            "arms": {
                "left": {"tcp": {"position_m": [-0.2, 0.3, 0.9], "euler_deg": [180, 0, -90]}, "opening_m": 0.08, "contact": "no_contact"},
                "right": {"tcp": {"position_m": [0.2, 0.3, 0.9], "euler_deg": [180, 0, -90]}, "opening_m": 0.08, "contact": "no_contact"},
            }
        }
        payload = {"status": "ok"}
        if scope in ("all", "static"):
            payload["static"] = static
        if scope in ("all", "state"):
            payload["state"] = state
        return ToolResult(payload)

    def begin_step(self, batch_id=None, step=0, *, shared_snapshot=False):
        self.step_log.append(("begin", step, shared_snapshot))

    def end_step(self):
        self.step_log.append(("end",))

    def show(self, camera=None, *, call_id=None, batch_id=None, step=None, task_id=None):
        self.step_log.append(("show", camera or "cam_head"))
        return ToolResult({"status": "ok", "camera": camera or "cam_head"}, images=(b"\xff\xd8\xff\xd9",))

    def locate(self, query, camera=None, *, call_id=None, batch_id=None, step=None, task_id=None):
        self.step_log.append(("locate", query))
        pos = [-0.15, 0.32, 0.80] if "红" in query else [0.15, 0.32, 0.80]
        return ToolResult(
            {
                "status": "found",
                "camera": camera or "cam_head",
                "objects": [{"position_m": pos, "euler_deg": [0.0, 0.0, 0.0], "size_local_m": [0.04, 0.04, 0.04]}],
            }
        )

    def measure(self, points=None, camera=None, *, vectors=None, annotate=False, call_id=None, batch_id=None, step=None, task_id=None):
        payload: dict = {"status": "ok", "camera": camera or "cam_head"}
        if points:
            payload["points"] = [
                {"index": i, "xy": pt["xy"], "status": "ok", "position_m": [0.1, 0.2, 0.8], "depth_m": 0.5, "normal_world": [0.0, 0.0, 1.0]}
                for i, pt in enumerate(points)
            ]
        if vectors:
            payload["vectors"] = [
                {
                    "index": i,
                    "point1": vec["point1"],
                    "point2": vec["point2"],
                    "status": "ok",
                    "point1_position_m": [0.0, 0.2, 0.8],
                    "point2_position_m": [0.1, 0.2, 0.8],
                    "delta_m": [0.1, 0.0, 0.0],
                    "length_m": 0.1,
                    "direction_world": [1.0, 0.0, 0.0],
                    "yaw_deg": 0.0,
                    "elevation_deg": 0.0,
                }
                for i, vec in enumerate(vectors)
            ]
        imgs = (b"\xff\xd8\xff\xd9",) if annotate else ()
        return ToolResult(payload, images=imgs)

    def move(self, arguments, *, call_id=None, batch_id=None, step=None, task_id=None):
        self.move_calls += 1
        if self.fail_next_move:
            self.fail_next_move = False
            return ToolResult({"status": "error", "code": "ik_failed", "message": "IK 不可达", "executed": "none"})
        warnings = ()
        if self.warn_next_move:
            self.warn_next_move = False
            warnings = ({"code": "object_dropped", "arm": arguments.get("arm", "left"), "message": "物体滑落"},)
        pos = arguments.get("position_m") or [0.0, 0.3, 0.9]
        euler = arguments.get("euler_deg") or [180.0, 0.0, -90.0]
        return ToolResult(
            {"status": "ok", "reached": True, "path": arguments.get("path", "auto"), "actual": {"position_m": pos, "euler_deg": euler}},
            warnings=warnings,
        )

    def grip(self, arguments, *, call_id=None, batch_id=None, step=None, task_id=None):
        return ToolResult({"status": "ok", "measured_opening_m": arguments["opening_m"], "contact": "no_contact"})

    def execute_actions(self, commands, *, batch_id=None, step=None, task_id=None):
        self.action_batches.append([(cmd.tool, dict(cmd.arguments)) for cmd in commands])
        return [
            self.move(cmd.arguments) if cmd.tool == "move" else self.grip(cmd.arguments)
            for cmd in commands
        ]


def _make_runner(bridge: FakeCodeBridge):
    events = EventLog()
    info = bridge.get_info("all").payload["static"]
    suite = HarnessToolSuite(bridge, events, static_info=info, full_feedback=True)
    dispatcher = suite.for_task("task-1")
    ctx = task_context(info, "task-1", "测试任务")
    return CodeRunner(dispatcher, info), dispatcher, ctx


class CodeRunnerTests(unittest.TestCase):
    def test_geometry_helpers_match_sim_conventions_and_align_axes(self):
        for euler in ([180.0, 0.0, -90.0], [35.0, -22.5, 118.25], [-170.0, 45.0, 12.0]):
            R = euler_to_rot(euler)
            np.testing.assert_allclose(R, euler_matrix(euler), atol=1e-12)
            roundtrip = rot_to_euler(R)
            np.testing.assert_allclose(euler_to_rot(roundtrip), euler_matrix(matrix_euler(R)), atol=1e-4)

        R_z = axis_angle_rot([0, 0, 1], 90.0)
        np.testing.assert_allclose(R_z @ np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), atol=1e-12)

        R_align = align_tcp_rot([0, 0, -1], [1, 0, 0], approach_axis_tcp=[0, 0, 1], closing_axis_tcp=[0, 1, 0])
        np.testing.assert_allclose(R_align @ np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), atol=1e-12)
        np.testing.assert_allclose(R_align @ np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(R_align)), 1.0, places=10)

    def test_persistent_session_shared_snapshot_parallel_actions_and_measure_shorthand(self):
        bridge = FakeCodeBridge()
        runner, _dispatcher, ctx = _make_runner(bridge)

        out1 = runner.execute_cell(
            (
                "# 观测并定位\n"
                "robo.show()\n"
                'obj = robo.locate("红色方块")["objects"][0]\n'
                "target = np.array(obj['position_m']) + np.array([0.0, 0.0, 0.08])\n"
                "m = robo.measure(points=[[0.5, 0.5]], vectors=[([0.4, 0.5], [0.6, 0.5])])\n"
                "print('target=', target.round(4).tolist(), 'len=', m['vectors'][0]['length_m'])\n"
                'robo.move(arm="left", position_m=target, euler_deg=rot_to_euler(euler_to_rot([180, 0, -90])))\n'
            ),
            batch_id=1,
            context=ctx,
        )
        self.assertEqual(out1.result["status"], "ok")
        self.assertIn("target= [-0.15, 0.32, 0.88]", out1.result["stdout"])
        # Only robo.show() attaches an image; robo.measure() defaults to annotate=False.
        self.assertEqual(len(out1.images), 1)
        out_ann = runner.execute_cell(
            "robo.measure(points=[[0.5, 0.5]], annotate=True)\n",
            batch_id=99,
            context=ctx,
        )
        self.assertEqual(out_ann.result["status"], "ok")
        self.assertEqual(len(out_ann.images), 1)
        self.assertEqual(bridge.step_log[:4], [("begin", 0, True), ("show", "cam_head"), ("locate", "红色方块"), ("end",)])

        out2 = runner.execute_cell(
            (
                "res = robo.parallel(\n"
                '    robo.move_cmd(arm="left", position_m=target),\n'
                '    robo.move_cmd(arm="right", position_m=[0.15, 0.32, 0.88]),\n'
                ")\n"
                "assert len(res) == 2\n"
                'robo.finish("completed")\n'
            ),
            batch_id=2,
            context=ctx,
        )
        self.assertEqual(out2.finish, {"status": "completed"})
        self.assertEqual(len(bridge.action_batches[-1]), 2)
        self.assertEqual([a[1]["arm"] for a in bridge.action_batches[-1]], ["left", "right"])

    def test_fail_fast_vs_local_recovery_and_uncatchable_safety_aborts(self):
        bridge = FakeCodeBridge()
        runner, _dispatcher, ctx = _make_runner(bridge)

        bridge.fail_next_move = True
        out_fail = runner.execute_cell(
            (
                'robo.move(arm="left", position_m=[-0.1, 0.3, 0.85])\n'
                'robo.move(arm="left", position_m=[-0.1, 0.3, 0.90])\n'
            ),
            batch_id=1,
            context=ctx,
        )
        self.assertEqual(out_fail.result["status"], "error")
        self.assertEqual(out_fail.result["code"], "ik_failed")
        self.assertEqual(bridge.move_calls, 1)

        bridge.fail_next_move = True
        out_recover = runner.execute_cell(
            (
                'r = robo.move(arm="left", position_m=[-0.1, 0.3, 0.85], path="line", check=False)\n'
                'if r["status"] != "ok":\n'
                '    r2 = robo.move(arm="left", position_m=[-0.1, 0.3, 0.85], path="auto")\n'
                '    print("recovered:", r2["status"])\n'
            ),
            batch_id=2,
            context=ctx,
        )
        self.assertEqual(out_recover.result["status"], "ok")
        self.assertIn("recovered: ok", out_recover.result["stdout"])
        self.assertEqual(bridge.move_calls, 3)

        bridge.warn_next_move = True
        out_warn = runner.execute_cell(
            (
                "try:\n"
                '    robo.move(arm="left", position_m=[-0.1, 0.3, 0.85])\n'
                '    robo.move(arm="left", position_m=[-0.1, 0.3, 0.90])\n'
                "except Exception:\n"
                '    print("should never catch warning")\n'
            ),
            batch_id=3,
            context=ctx,
        )
        self.assertEqual(out_warn.result["status"], "warning")
        self.assertEqual(out_warn.result["warnings"][0]["code"], "object_dropped")
        self.assertNotIn("stdout", out_warn.result)
        self.assertEqual(bridge.move_calls, 4)

        guided = iter([False, True])
        out_guide = runner.execute_cell(
            (
                "try:\n"
                '    robo.move(arm="left", position_m=[-0.1, 0.3, 0.85])\n'
                '    robo.move(arm="left", position_m=[-0.1, 0.3, 0.90])\n'
                "except Exception:\n"
                '    print("should never catch guidance")\n'
            ),
            batch_id=4,
            context=ctx,
            before_step=lambda: next(guided),
        )
        self.assertEqual(out_guide.result["status"], "warning")
        self.assertEqual(out_guide.result["code"], "user_guidance")
        self.assertEqual(bridge.move_calls, 5)

    def test_sandbox_blocks_unsafe_imports_dunders_and_infinite_loops(self):
        bridge = FakeCodeBridge()
        runner, _dispatcher, ctx = _make_runner(bridge)

        bad_import = runner.execute_cell("import os\nprint(os.getcwd())", batch_id=1, context=ctx)
        self.assertEqual(bad_import.result["status"], "error")
        self.assertEqual(bad_import.result["code"], "invalid_code")

        bad_dunder = runner.execute_cell("x = ().__class__.__bases__", batch_id=2, context=ctx)
        self.assertEqual(bad_dunder.result["status"], "error")
        self.assertEqual(bad_dunder.result["code"], "invalid_code")

        inf_loop = runner.execute_cell("while True:\n    x = 1", batch_id=3, context=ctx)
        self.assertEqual(inf_loop.result["status"], "error")
        self.assertEqual(inf_loop.result["code"], "cell_step_limit")

    def test_motion_compaction_moved_arms_contact_overwrite_and_feedback_filtering(self):
        class ScriptedMotionBridge(FakeCodeBridge):
            def __init__(self, *, static_arms=None):
                super().__init__()
                self.static_arms = static_arms
                self.move_queue: list[ToolResult] = []
                self.grip_queue: list[ToolResult] = []

            def get_info(self, scope="all", *, call_id=None, batch_id=None, step=None, task_id=None):
                res = super().get_info(scope, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
                if self.static_arms is not None and "static" in res.payload:
                    res.payload["static"]["arms"] = self.static_arms
                return res

            def move(self, arguments, *, call_id=None, batch_id=None, step=None, task_id=None):
                if self.move_queue:
                    self.move_calls += 1
                    return self.move_queue.pop(0)
                return super().move(arguments, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)

            def grip(self, arguments, *, call_id=None, batch_id=None, step=None, task_id=None):
                if self.grip_queue:
                    return self.grip_queue.pop(0)
                return super().grip(arguments, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)

        self.assertEqual(MAX_STDOUT_CHARS, 4096)

        # 1. Multi-step move/grip loop folds cleanly into moved_arms & omits empty feedback;
        #    bilateral_contact -> subsequent move with raw no_contact overwrites contact cleanly;
        #    drive_target_opening_m is recorded when blocked and cleared when unblocked.
        bridge = ScriptedMotionBridge()
        bridge.grip_queue = [
            ToolResult(
                {
                    "status": "ok",
                    "measured_opening_m": 0.0402,
                    "drive_target_opening_m": 0.0,
                    "contact": {"status": "bilateral_contact", "forces_n": {"left": 2.345, "right": 2.111}},
                }
            ),
            ToolResult(
                {
                    "status": "ok",
                    "measured_opening_m": 0.08,
                    "drive_target_opening_m": 0.08,
                    "contact": {"status": "no_contact", "forces_n": {}},
                }
            ),
        ]
        bridge.move_queue = [
            ToolResult(
                {
                    "status": "ok",
                    "reached": True,
                    "path": "auto",
                    "actual": {"position_m": [-0.15, 0.32, 0.88], "euler_deg": [180.0, 0.0, -90.0]},
                    "contact": {"status": "bilateral_contact", "forces_n": {"left": 2.0, "right": 2.0}},
                }
            ),
            ToolResult(
                {
                    "status": "ok",
                    "reached": True,
                    "path": "line",
                    "actual": {"position_m": [0.15, 0.32, 0.89], "euler_deg": [180.0, 0.0, -90.0]},
                    "contact": {"status": "no_contact", "forces_n": {}},
                }
            ),
        ]
        runner, _dispatcher, ctx = _make_runner(bridge)
        with redirect_stdout(io.StringIO()):
            out_blocked = runner.execute_cell(
                (
                    'g = robo.grip(arm="left", opening_m=0.0)\n'
                    'm1 = robo.move(arm="left", position_m=[-0.15, 0.32, 0.88])\n'
                    'assert g["contact"]["status"] == "bilateral_contact"\n'
                    'assert m1["actual"]["position_m"] == [-0.15, 0.32, 0.88]\n'
                ),
                batch_id=1,
                context=ctx,
            )
        self.assertEqual(out_blocked.result["status"], "ok")
        self.assertNotIn("feedback", out_blocked.result)
        self.assertEqual(len(out_blocked.executed_tools), 2)
        self.assertEqual(len(out_blocked.call_ids), 2)
        self.assertEqual(
            out_blocked.result["moved_arms"],
            {
                "left": {
                    "grips": 1,
                    "moves": 1,
                    "opening_m": 0.0402,
                    "drive_target_opening_m": 0.0,
                    "tcp": {"position_m": [-0.15, 0.32, 0.88], "euler_deg": [180.0, 0.0, -90.0]},
                    "contact": {"status": "bilateral_contact", "forces_n": {"left": 2.0, "right": 2.0}},
                }
            },
        )

        # Next cell: bilateral_contact -> move returning raw no_contact MUST overwrite contact (not leave stale bilateral!)
        bridge.grip_queue.insert(
            0,
            ToolResult(
                {
                    "status": "ok",
                    "measured_opening_m": 0.04,
                    "drive_target_opening_m": 0.0,
                    "contact": {"status": "bilateral_contact", "forces_n": {"left": 2.5, "right": 2.5}},
                }
            ),
        )
        with redirect_stdout(io.StringIO()):
            out_overwrite = runner.execute_cell(
                (
                    'robo.grip(arm="left", opening_m=0.0)\n'
                    'robo.move(arm="left", position_m=[0.15, 0.32, 0.89], path="line")\n'
                    'robo.grip(arm="left", opening_m=0.08)\n'
                ),
                batch_id=2,
                context=ctx,
            )
        self.assertEqual(out_overwrite.result["status"], "ok")
        self.assertNotIn("feedback", out_overwrite.result)
        left_info = out_overwrite.result["moved_arms"]["left"]
        self.assertEqual(left_info["moves"], 1)
        self.assertEqual(left_info["grips"], 2)
        self.assertEqual(left_info["opening_m"], 0.08)
        self.assertEqual(left_info["contact"], "no_contact")
        self.assertNotIn("drive_target_opening_m", left_info)

        # Explicitly check move-only transition bilateral_contact -> no_contact (no second grip)
        bridge.grip_queue = [
            ToolResult(
                {
                    "status": "ok",
                    "measured_opening_m": 0.04,
                    "drive_target_opening_m": 0.0,
                    "contact": {"status": "bilateral_contact", "forces_n": {"left": 2.2, "right": 2.2}},
                }
            )
        ]
        bridge.move_queue = [
            ToolResult(
                {
                    "status": "ok",
                    "reached": True,
                    "path": "line",
                    "actual": {"position_m": [0.1, 0.3, 0.9], "euler_deg": [180.0, 0.0, -90.0]},
                    "contact": {"status": "no_contact", "forces_n": {}},
                }
            )
        ]
        with redirect_stdout(io.StringIO()):
            out_lost = runner.execute_cell(
                'robo.grip(arm="left", opening_m=0.0)\nrobo.move(arm="left", position_m=[0.1, 0.3, 0.9], path="line")\n',
                batch_id=3,
                context=ctx,
            )
        self.assertNotIn("feedback", out_lost.result)
        self.assertEqual(out_lost.result["moved_arms"]["left"]["contact"], "no_contact")

        # 2. executed="none" error move does NOT increment moves & DOES stay in feedback;
        #    approximate=True / note / reached=False motions stay in feedback while updating moved_arms;
        #    perception tools always stay in feedback.
        bridge.move_queue = [
            ToolResult({"status": "error", "code": "ik_failed", "message": "IK 不可达", "executed": "none"}),
            ToolResult(
                {
                    "status": "ok",
                    "reached": True,
                    "approximate": True,
                    "path": "auto",
                    "note": "改用近似姿态",
                    "target": {"position_m": [0.0, 0.3, 0.9], "euler_deg": [180.0, 0.0, -90.0]},
                    "planned": {"position_m": [0.0, 0.3, 0.9], "euler_deg": [178.0, 0.0, -90.0]},
                    "actual": {"position_m": [0.0, 0.3, 0.9], "euler_deg": [178.0, 0.0, -90.0]},
                    "position_error_m": 0.001,
                    "rotation_error_deg": 2.0,
                    "contact": "no_contact",
                }
            ),
            ToolResult(
                {
                    "status": "ok",
                    "reached": True,
                    "path": "line",
                    "actual": {"position_m": [0.05, 0.3, 0.9], "euler_deg": [180.0, 0.0, -90.0]},
                    "contact": "no_contact",
                }
            ),
        ]
        bridge.grip_queue = [
            ToolResult(
                {
                    "status": "ok",
                    "measured_opening_m": 0.05,
                    "contact": "no_contact",
                    "note": "夹爪微调完成",
                }
            )
        ]
        with redirect_stdout(io.StringIO()):
            out_mixed = runner.execute_cell(
                (
                    'robo.show()\n'
                    'robo.move(arm="right", position_m=[0.4, 0.3, 0.9], check=False)\n'
                    'robo.move(arm="left", position_m=[0.0, 0.3, 0.9])\n'
                    'robo.move(arm="left", position_m=[0.05, 0.3, 0.9], path="line")\n'
                    'robo.grip(arm="left", opening_m=0.05)\n'
                ),
                batch_id=4,
                context=ctx,
            )
        self.assertEqual(out_mixed.result["status"], "ok")
        # right arm had only executed="none" error -> not added to moved_arms
        self.assertNotIn("right", out_mixed.result["moved_arms"])
        self.assertEqual(out_mixed.result["moved_arms"]["left"]["moves"], 2)
        self.assertEqual(out_mixed.result["moved_arms"]["left"]["grips"], 1)
        # feedback keeps show, right error move, left approximate move, left note grip; omits routine left line move
        fb_names = [(f["name"], f.get("arm"), f["status"]) for f in out_mixed.result["feedback"]]
        self.assertEqual(
            fb_names,
            [
                ("show", None, "ok"),
                ("move", "right", "error"),
                ("move", "left", "ok"),
                ("grip", "left", "ok"),
            ],
        )
        self.assertTrue(out_mixed.result["feedback"][2]["approximate"])
        self.assertEqual(out_mixed.result["feedback"][3]["note"], "夹爪微调完成")

        # 3. Parallel actions also fold routine motions into moved_arms and keep errors/aborted in feedback
        bridge.move_queue = [
            ToolResult(
                {
                    "status": "ok",
                    "reached": True,
                    "path": "auto",
                    "actual": {"position_m": [-0.1, 0.3, 0.9], "euler_deg": [180.0, 0.0, -90.0]},
                    "contact": "no_contact",
                }
            ),
            ToolResult(
                {
                    "status": "ok",
                    "reached": True,
                    "path": "auto",
                    "actual": {"position_m": [0.1, 0.3, 0.9], "euler_deg": [180.0, 0.0, -90.0]},
                    "contact": {"status": "bilateral_contact", "forces_n": {"left": 1.5, "right": 1.5}},
                }
            ),
        ]
        with redirect_stdout(io.StringIO()):
            out_par = runner.execute_cell(
                (
                    "robo.parallel(\n"
                    '    robo.move_cmd(arm="left", position_m=[-0.1, 0.3, 0.9]),\n'
                    '    robo.move_cmd(arm="right", position_m=[0.1, 0.3, 0.9]),\n'
                    ")\n"
                ),
                batch_id=5,
                context=ctx,
            )
        self.assertEqual(out_par.result["status"], "ok")
        self.assertNotIn("feedback", out_par.result)
        self.assertEqual(set(out_par.result["moved_arms"]), {"left", "right"})
        self.assertEqual(out_par.result["moved_arms"]["right"]["contact"]["status"], "bilateral_contact")

        # 4. Single-arm default arm key resolution (dict, list, and fallback "default") + stdout truncation at 4096
        for static_arms, expected_key in (
            ({"arm0": {"opening_range_m": [0.0, 0.08]}}, "arm0"),
            (["solo_arm"], "solo_arm"),
            ({}, "default"),
        ):
            with self.subTest(expected_key=expected_key):
                sb = ScriptedMotionBridge(static_arms=static_arms)
                s_runner, _s_disp, s_ctx = _make_runner(sb)
                with redirect_stdout(io.StringIO()):
                    s_out = s_runner.execute_cell(
                        "robo.move(position_m=[0.1, 0.2, 0.85])\nrobo.grip(opening_m=0.04)\n",
                        batch_id=1,
                        context=s_ctx,
                    )
                self.assertNotIn("feedback", s_out.result)
                self.assertEqual(list(s_out.result["moved_arms"]), [expected_key])
                self.assertEqual(s_out.result["moved_arms"][expected_key]["moves"], 1)
                self.assertEqual(s_out.result["moved_arms"][expected_key]["grips"], 1)

        with redirect_stdout(io.StringIO()):
            out_trunc = runner.execute_cell('print("A" * 5000)\n', batch_id=6, context=ctx)
        self.assertIn("...[stdout truncated]", out_trunc.result["stdout"])
        self.assertLessEqual(len(out_trunc.result["stdout"]), MAX_STDOUT_CHARS + 32)

    def test_p0_sandbox_hardening_blocks_bare_except_private_attrs_and_module_escapes(self):
        bridge = FakeCodeBridge()
        runner, _dispatcher, ctx = _make_runner(bridge)

        blocked_cells = [
            ("bare_except", "try:\n    robo.show()\nexcept:\n    pass"),
            ("private_runner", "b = robo._runner"),
            ("numpy_f2py", "import numpy.f2py as f2py"),
            ("numpy_ctypeslib", "import numpy.ctypeslib as cl"),
            ("from_statistics_sys", "from statistics import sys"),
            ("wildcard_import", "from math import *"),
            ("ndarray_tofile", "np.array([1, 2]).tofile('/tmp/should_not_exist.bin')"),
        ]
        for label, code in blocked_cells:
            with self.subTest(case=label), redirect_stdout(io.StringIO()):
                out = runner.execute_cell(code, batch_id=10, context=ctx)
                self.assertEqual(out.result["status"], "error")
                self.assertEqual(out.result["code"], "invalid_code")

        runtime_blocked = [
            ("statistics_sys", "import statistics\nx = statistics.sys"),
            ("numpy_load", "np.load('/etc/hosts')"),
            ("numpy_savetxt", "np.savetxt('/tmp/should_not_exist.txt', [1])"),
            ("safe_module_readonly", "np.foo = 1"),
        ]
        for label, code in runtime_blocked:
            with self.subTest(case=label), redirect_stdout(io.StringIO()):
                out = runner.execute_cell(code, batch_id=11, context=ctx)
                self.assertEqual(out.result["status"], "error")
                self.assertEqual(out.result["code"], "code_runtime_error")

        # Legitimate numpy.linalg & statistics usage continues to work
        with redirect_stdout(io.StringIO()):
            ok_out = runner.execute_cell(
                "import numpy.linalg as la\n"
                "from numpy.linalg import norm\n"
                "import statistics\n"
                "print(round(float(la.norm([3, 4])), 1), round(float(norm([3, 4])), 1), statistics.mean([1, 3]))\n",
                batch_id=12,
                context=ctx,
            )
        self.assertEqual(ok_out.result["status"], "ok")
        self.assertEqual(ok_out.result["stdout"], "5.0 5.0 2")

    def test_p0_hard_bridge_aborts_cannot_be_swallowed_by_except_exception(self):
        from bridge.protocol import BridgeControlFault, BridgeTaskTimeout, BridgeUserStop

        for exc_cls in (BridgeControlFault, BridgeUserStop, BridgeTaskTimeout):
            for parallel in (False, True):
                with self.subTest(exc=exc_cls.__name__, parallel=parallel):
                    class FaultBridge(FakeCodeBridge):
                        def execute_actions(self, commands, *, batch_id=None, step=None, task_id=None):
                            raise exc_cls(f"boom:{exc_cls.__name__}")

                    bridge = FaultBridge()
                    runner, _dispatcher, ctx = _make_runner(bridge)
                    body = (
                        'robo.parallel(robo.move_cmd(arm="left", position_m=[0.0, 0.3, 0.9]))'
                        if parallel
                        else 'robo.move(arm="left", position_m=[0.0, 0.3, 0.9])'
                    )
                    code = f"try:\n    {body}\nexcept Exception as e:\n    print('swallowed', e)\n"
                    with redirect_stdout(io.StringIO()), self.assertRaises(exc_cls):
                        runner.execute_cell(code, batch_id=1, context=ctx)

    def test_p0_sdk_returns_deep_copies_and_protects_feedback_and_static_info(self):
        bridge = FakeCodeBridge()
        runner, _dispatcher, ctx = _make_runner(bridge)

        with redirect_stdout(io.StringIO()):
            out = runner.execute_cell(
                (
                    'm = robo.measure(points=[[0.5, 0.5]], annotate=False)\n'
                    'p = m["points"][0]["position_m"]\n'
                    'p[2] += 0.05\n'
                    'loc = robo.locate("红色方块")\n'
                    'loc["objects"][0]["position_m"][0] += 0.5\n'
                    'si = robo.static_info\n'
                    'si["arms"]["left"]["opening_range_m"][1] = 9.99\n'
                ),
                batch_id=1,
                context=ctx,
            )
        self.assertEqual(out.result["status"], "ok")
        fb = out.result["feedback"]
        self.assertEqual(fb[0]["points"][0]["position_m"], [0.1, 0.2, 0.8])
        self.assertEqual(fb[1]["objects"][0]["position_m"], [-0.15, 0.32, 0.8])
        self.assertEqual(runner.static_info["arms"]["left"]["opening_range_m"], [0.0, 0.08])

    def test_p0_align_tcp_rot_uses_robot_specific_axes_and_accepts_positional_or_arm_args(self):
        class X5AxisBridge(FakeCodeBridge):
            def get_info(self, scope="all", *, call_id=None, batch_id=None, step=None, task_id=None):
                res = super().get_info(scope, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
                if "static" in res.payload:
                    for arm in res.payload["static"]["arms"].values():
                        arm["approach_axis_tcp"] = [0.0, -0.0096, 1.0]
                        arm["closing_axis_tcp"] = [-1.0, 0.0, 0.0]
                return res

        bridge = X5AxisBridge()
        runner, _dispatcher, ctx = _make_runner(bridge)
        with redirect_stdout(io.StringIO()):
            out = runner.execute_cell(
                (
                    'spec = robo.static_info["arms"]["left"]\n'
                    'R_default = align_tcp_rot([0, 0, -1], [1, 0, 0])\n'
                    'closing_world = (R_default @ np.array(spec["closing_axis_tcp"])).round(4).tolist()\n'
                    'approach_world = (R_default @ np.array(spec["approach_axis_tcp"])).round(4).tolist()\n'
                    'R_pos = align_tcp_rot([0, 0, -1], [1, 0, 0], [0, 0, 1], [0, 1, 0])\n'
                    'R_arm = align_tcp_rot([0, 0, -1], [1, 0, 0], arm="left")\n'
                    'assert np.allclose(R_default, R_arm, atol=1e-9)\n'
                    'print(closing_world, approach_world, (R_pos @ np.array([0, 1, 0])).round(4).tolist())\n'
                ),
                batch_id=1,
                context=ctx,
            )
        self.assertEqual(out.result["status"], "ok")
        self.assertIn("[1.0, 0.0, 0.0]", out.result["stdout"])
        self.assertIn("[0.0, 0.0, -1.0]", out.result["stdout"])

    def test_p1_namespace_protection_robo_finish_guidance_and_grip_status_compaction(self):
        class MuJoCoGripBridge(FakeCodeBridge):
            def grip(self, arguments, *, call_id=None, batch_id=None, step=None, task_id=None):
                return ToolResult(
                    {
                        "status": "reached_opening",
                        "measured_opening_m": arguments["opening_m"],
                        "drive_target_opening_m": 0.0,
                        "contact": {"status": "bilateral_contact", "forces_n": {"left": 1.2, "right": 1.2}},
                    }
                )

            def move(self, arguments, *, call_id=None, batch_id=None, step=None, task_id=None):
                res = super().move(arguments, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
                res.payload["contact"] = {"status": "no_contact", "forces_n": {}}
                return res

        bridge = MuJoCoGripBridge()
        runner, _dispatcher, ctx = _make_runner(bridge)

        # 1. Core bindings restored across cells even if overwritten in Turn 1
        with redirect_stdout(io.StringIO()):
            out1 = runner.execute_cell("robo = 123\nnp = None\nuser_var = 42\n", batch_id=1, context=ctx)
        self.assertEqual(out1.result["status"], "ok")
        with redirect_stdout(io.StringIO()):
            out2 = runner.execute_cell(
                (
                    'g = robo.grip(arm="left", opening_m=0.04)\n'
                    'm = robo.move(arm="left", position_m=[0.0, 0.3, 0.9])\n'
                    'assert m["contact"] == "no_contact"\n'
                    'print(user_var, np.array([1, 2]).tolist(), g["status"])\n'
                ),
                batch_id=2,
                context=ctx,
            )
        self.assertEqual(out2.result["status"], "ok")
        # reached_opening grip folded into moved_arms (NOT duplicated in feedback)
        self.assertNotIn("feedback", out2.result)
        # move returning no_contact clears stale drive_target_opening_m from prior grip!
        self.assertNotIn("drive_target_opening_m", out2.result["moved_arms"]["left"])
        self.assertEqual(out2.result["moved_arms"]["left"]["contact"], "no_contact")
        self.assertIn("42 [1, 2] reached_opening", out2.result["stdout"])

        # 2. robo.finish respects user_guidance and matches native finish VERDICT normalization
        guided = iter([False, True])
        with redirect_stdout(io.StringIO()):
            out_g = runner.execute_cell(
                'robo.move(arm="left", position_m=[0.0, 0.3, 0.9])\nrobo.finish("completed")\n',
                batch_id=3,
                context=ctx,
                before_step=lambda: next(guided),
            )
        self.assertIsNone(out_g.finish)
        self.assertEqual(out_g.result["status"], "warning")
        self.assertEqual(out_g.result["code"], "user_guidance")

        with redirect_stdout(io.StringIO()):
            out_empty_msg = runner.execute_cell('robo.finish("completed", "")\n', batch_id=4, context=ctx)
        self.assertEqual(out_empty_msg.finish, {"status": "completed"})

        with redirect_stdout(io.StringIO()):
            out_bad_msg = runner.execute_cell('robo.finish("failed", 123)\n', batch_id=5, context=ctx)
        self.assertIsNone(out_bad_msg.finish)
        self.assertEqual(out_bad_msg.result["status"], "error")

    def test_p1_end_step_error_does_not_mask_hard_abort_and_events_handles_missing_approx_fields(self):
        from bridge.protocol import BridgeControlFault, BridgeUserStop

        class BadEndStepBridge(FakeCodeBridge):
            def execute_actions(self, commands, *, batch_id=None, step=None, task_id=None):
                raise BridgeUserStop("user stop")

            def end_step(self):
                raise BridgeControlFault("end_step network failure")

        bridge = BadEndStepBridge()
        runner, _dispatcher, ctx = _make_runner(bridge)
        with redirect_stdout(io.StringIO()), self.assertRaises(BridgeUserStop):
            runner.execute_cell('robo.move(arm="left", position_m=[0.0, 0.3, 0.9])\n', batch_id=1, context=ctx)

        # EventLog.tool_result handles approximate=True move missing optional target/planned/error fields
        class MinimalApproxBridge(FakeCodeBridge):
            def move(self, arguments, *, call_id=None, batch_id=None, step=None, task_id=None):
                return ToolResult(
                    {
                        "status": "ok",
                        "approximate": True,
                        "path": "auto",
                        "actual": {"position_m": [0.0, 0.3, 0.9], "euler_deg": [180.0, 0.0, -90.0]},
                    }
                )

        b2 = MinimalApproxBridge()
        r2, _d2, c2 = _make_runner(b2)
        with redirect_stdout(io.StringIO()):
            out = r2.execute_cell('robo.move(arm="left", position_m=[0.0, 0.3, 0.9])\n', batch_id=1, context=c2)
        self.assertEqual(out.result["status"], "ok")
        self.assertTrue(out.result["feedback"][0]["approximate"])

    def test_p1_sequential_execute_actions_short_circuits_after_error(self):
        from bridge.base import RobotBridge
        from bridge.protocol import ActionCommand

        class SeqBridge(RobotBridge):
            def __init__(self):
                self.grip_called = 0

            def show(self, camera=None, **kw):
                return ToolResult({"status": "ok"})

            def locate(self, query, camera=None, **kw):
                return ToolResult({"status": "not_found"})

            def move(self, arguments, **kw):
                return ToolResult({"status": "error", "code": "ik_failed", "message": "IK fail", "executed": "none"})

            def grip(self, arguments, **kw):
                self.grip_called += 1
                return ToolResult({"status": "ok", "measured_opening_m": arguments["opening_m"]})

        sb = SeqBridge()
        results = sb.execute_actions(
            [
                ActionCommand(1, "move", {"position_m": [0, 0, 0]}),
                ActionCommand(2, "grip", {"opening_m": 0.04}),
            ]
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].payload["status"], "error")
        self.assertEqual(results[1].payload["status"], "aborted")
        self.assertEqual(results[1].payload["executed"], "none")
        self.assertEqual(sb.grip_called, 0)


if __name__ == "__main__":
    unittest.main()
