"""End-to-end HTTP/JSON bridge tests: full protocol, minimal 4-tool backend, zero /warnings polling, auth & urgent stop."""

import base64
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from bridge.http_client import HttpBridge
from bridge.http_server import BridgeHTTPServer
from bridge.protocol import ActionCommand, BridgeControlFault, ToolBatch, ToolResult
from harness.config import DEFAULTS, validate_bridge_config
from harness.episode import Harness
from harness.events import EventLog
from harness.protocol import Decision

from tests.test_harness_tools_and_loop import FakeRobotBridge, JPEG_A, ScriptedGateway


class BlockingMoveBridge(FakeRobotBridge):
    """Simulates a real-robot controller whose move() blocks until emergency_stop() fires."""

    def __init__(self):
        super().__init__(arms=("main",))
        self.move_entered = threading.Event()
        self.stop_signal = threading.Event()

    def move(self, arguments, *, call_id=None, batch_id=None, step=None, task_id=None):
        self.move_entered.set()
        stopped = self.stop_signal.wait(timeout=3.0)
        return ToolResult({"status": "error", "code": "emergency_stopped" if stopped else "timeout", "message": "stopped"})

    def emergency_stop(self, reason=""):
        self.emergency_stops.append(reason)
        self.stop_signal.set()
        return {"status": "ok", "stopped": True}


class MinimalFourToolHTTPServer:
    """Minimal HTTP robot server implementing ONLY show/locate/move/grip/emergency_stop (404 for optional routes)."""

    def __init__(self):
        self.calls = []
        ref = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                pass

            def _send(self, code, data):
                raw = json.dumps(data).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                ref.calls.append((f"GET {self.path}", {}))
                self._send(404, {"status": "error", "code": "not_found", "message": self.path})

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                ref.calls.append((self.path, body))
                if self.path == "/tools/show":
                    return self._send(
                        200,
                        {"status": "ok", "camera": "cam0", "image_b64": base64.b64encode(JPEG_A).decode("ascii")},
                    )
                if self.path == "/tools/locate":
                    return self._send(
                        200,
                        {
                            "status": "found",
                            "camera": "cam0",
                            "objects": [{"position_m": [0.2, 0.3, 0.4], "euler_deg": [0, 0, 0], "size_local_m": [0.05, 0.05, 0.05]}],
                            "unresolved": [],
                        },
                    )
                if self.path == "/tools/move":
                    return self._send(
                        200,
                        {"status": "ok", "actual": {"position_m": [0.2, 0.3, 0.5], "euler_deg": [180, 0, 0]}, "reached": True},
                    )
                if self.path == "/tools/grip":
                    return self._send(
                        200,
                        {"status": "ok", "measured_opening_m": body["arguments"]["opening_m"], "contact": "no_contact"},
                    )
                if self.path == "/emergency_stop":
                    return self._send(200, {"status": "ok"})
                return self._send(404, {"status": "error", "code": "not_found", "message": self.path})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self):
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self):
        self._thread.start()
        return self.url

    def close(self):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)


class HttpBridgeEndToEndTests(unittest.TestCase):
    def test_full_harness_task_and_dual_arm_actions_over_http(self):
        backend = FakeRobotBridge(arms=("left", "right"), cameras=("head", "left_wrist"))
        server = BridgeHTTPServer(backend, host="127.0.0.1", port=0, api_key="secret-123")
        url = server.start_background()
        http_bridge = HttpBridge(validate_bridge_config({"type": "http", "base_url": url, "api_key": "secret-123"}))
        try:
            gateway = ScriptedGateway(
                [
                    lambda batch_id, _ctx: Decision(
                        batch=ToolBatch(
                            batch_id,
                            [
                                {"steps": 0, "name": "show", "arguments": {"camera": "head"}},
                                {"steps": 0, "name": "locate", "arguments": {"query": "红色方块", "camera": "head"}},
                                {"steps": 1, "name": "move", "arguments": {"arm": "left", "position_m": [-0.1, 0.3, 0.9]}},
                                {"steps": 1, "name": "grip", "arguments": {"arm": "right", "opening_m": 0.02}},
                                {"steps": 2, "name": "get_info", "arguments": {"scope": "state"}},
                            ],
                        )
                    ),
                    Decision(finish={"status": "completed", "message": "HTTP 闭环成功"}),
                ]
            )
            config = {**DEFAULTS, "tools": {**DEFAULTS["tools"], "get_info": True}}
            with tempfile.TemporaryDirectory() as tmp:
                harness = Harness(http_bridge, gateway, config, EventLog(), skills_dir=Path(tmp))
                with redirect_stdout(io.StringIO()):
                    result = harness.run_task("HTTP 双臂测试")
            self.assertTrue(result["success"])
            self.assertEqual(result["actions_executed"], 2)
            action_batches = [args for name, args in backend.calls if name == "execute_actions"]
            self.assertEqual(len(action_batches), 1)
            self.assertEqual(len(action_batches[0]["tools"]), 2)
            self.assertEqual(action_batches[0]["call_ids"], [3, 4])
            self.assertEqual(action_batches[0]["batch_id"], 1)
            self.assertEqual(action_batches[0]["step"], 1)
        finally:
            http_bridge.close()
            server.close()

    def test_minimal_four_tool_http_backend_degrades_gracefully_without_polling_warnings(self):
        srv = MinimalFourToolHTTPServer()
        url = srv.start()
        http_bridge = HttpBridge(validate_bridge_config({"type": "http", "base_url": url}))
        try:
            gateway = ScriptedGateway(
                [
                    lambda batch_id, _ctx: Decision(
                        batch=ToolBatch(
                            batch_id,
                            [
                                {"steps": 0, "name": "show", "arguments": {}},
                                {"steps": 0, "name": "locate", "arguments": {"query": "方块"}},
                                {"steps": 1, "name": "move", "arguments": {"position_m": [0.2, 0.3, 0.5]}},
                                {"steps": 1, "name": "grip", "arguments": {"opening_m": 0.03}},
                            ],
                        )
                    ),
                    Decision(finish={"status": "completed", "message": "done"}),
                ]
            )
            with tempfile.TemporaryDirectory() as tmp:
                harness = Harness(http_bridge, gateway, DEFAULTS, EventLog(), skills_dir=Path(tmp))
                self.assertFalse(harness.tool_suite.supports_get_info)
                self.assertFalse(harness.tool_suite.supports_measure)
                self.assertNotIn("get_info", harness.tool_suite.specs)
                self.assertNotIn("measure", harness.tool_suite.specs)
                with redirect_stdout(io.StringIO()):
                    result = harness.run_task("最小 HTTP 后端")
            self.assertTrue(result["success"])
            direct = http_bridge.measure([{"xy": [0.5, 0.5]}])
            self.assertEqual(direct.payload["status"], "error")
            self.assertEqual(direct.payload["code"], "unsupported_tool")
            # wait() gracefully degrades to local wait when minimal HTTP server returns 404 for /tools/wait
            waited = http_bridge.wait(0.05)
            self.assertEqual(waited.payload["status"], "ok")
            self.assertAlmostEqual(waited.payload["waited_s"], 0.05, places=2)
            paths = [p for p, _ in srv.calls]
            self.assertIn("/tools/move", paths)
            self.assertIn("/tools/grip", paths)
            self.assertNotIn("GET /warnings", paths)
            self.assertNotIn("/lifecycle/begin_subtask", paths)
            self.assertNotIn("/lifecycle/end_subtask", paths)
        finally:
            http_bridge.close()
            srv.close()

    def test_measure_over_http_roundtrip(self):
        backend = FakeRobotBridge(arms=("main",), cameras=("head",), supports_measure=True)
        server = BridgeHTTPServer(backend, host="127.0.0.1", port=0)
        url = server.start_background()
        http_bridge = HttpBridge(validate_bridge_config({"type": "http", "base_url": url}))
        try:
            info = http_bridge.get_info("all")
            self.assertEqual(info.payload["status"], "ok")
            self.assertTrue(http_bridge.supports_measure)
            res = http_bridge.measure([{"xy": [0.25, 0.75], "label": "p0"}], camera="head", annotate=True)
            self.assertEqual(res.payload["status"], "ok")
            self.assertTrue(res.payload["annotated"])
            self.assertEqual(res.payload["points"][0]["label"], "p0")
            self.assertEqual(res.payload["points"][0]["normal_world"], [0.0, 0.0, 1.0])
            self.assertNotIn("vectors", res.payload)
            self.assertTrue(res.images)

            vec_res = http_bridge.measure(
                vectors=[{"point1": [0.25, 0.5], "point2": [0.75, 0.5], "label": "edge"}],
                camera="head",
                annotate=True,
            )
            self.assertEqual(vec_res.payload["status"], "ok")
            self.assertTrue(vec_res.payload["annotated"])
            self.assertNotIn("points", vec_res.payload)
            self.assertEqual(vec_res.payload["vectors"][0]["label"], "edge")
            self.assertGreater(vec_res.payload["vectors"][0]["length_m"], 0.0)
            self.assertIn("direction_world", vec_res.payload["vectors"][0])
            self.assertIn("yaw_deg", vec_res.payload["vectors"][0])
            self.assertIn("elevation_deg", vec_res.payload["vectors"][0])
            self.assertTrue(vec_res.images)

            both_res = http_bridge.measure(
                points=[{"xy": [0.5, 0.5], "label": "center"}],
                vectors=[{"point1": [0.5, 0.25], "point2": [0.5, 0.75], "label": "axis_y"}],
                camera="head",
                annotate=False,
            )
            self.assertEqual(both_res.payload["status"], "ok")
            self.assertEqual(len(both_res.payload["points"]), 1)
            self.assertEqual(len(both_res.payload["vectors"]), 1)
            self.assertAlmostEqual(both_res.payload["vectors"][0]["yaw_deg"], 90.0, places=2)
            self.assertEqual(both_res.images, ())

            wait_res = http_bridge.wait(0.1)
            self.assertEqual(wait_res.payload["status"], "ok")
            self.assertAlmostEqual(wait_res.payload["waited_s"], 0.1, places=2)
        finally:
            http_bridge.close()
            server.close()

    def test_emergency_stop_bypasses_blocked_move_over_http(self):
        backend = BlockingMoveBridge()
        server = BridgeHTTPServer(backend, host="127.0.0.1", port=0)
        url = server.start_background()
        http_bridge = HttpBridge(validate_bridge_config({"type": "http", "base_url": url, "request_timeout_s": 5.0}))
        move_outcome = []

        def run_move():
            move_outcome.append(http_bridge.move({"position_m": [0.1, 0.2, 0.3]}))

        try:
            t = threading.Thread(target=run_move)
            t.start()
            self.assertTrue(backend.move_entered.wait(timeout=2.0))
            started = time.monotonic()
            stop_res = http_bridge.emergency_stop("operator_abort")
            elapsed = time.monotonic() - started
            t.join(timeout=2.0)
            self.assertEqual(stop_res["status"], "ok")
            self.assertLess(elapsed, 1.0)
            self.assertEqual(backend.emergency_stops, ["operator_abort"])
            self.assertEqual(move_outcome[0].payload["code"], "emergency_stopped")
        finally:
            http_bridge.close()
            server.close()

    def test_http_control_fault_and_auth_enforcement(self):
        backend = FakeRobotBridge(arms=("main",))
        backend.fail_next_action = BridgeControlFault("驱动器过流")
        server = BridgeHTTPServer(backend, host="127.0.0.1", port=0, api_key="tok-abc")
        url = server.start_background()
        bad_client = HttpBridge(validate_bridge_config({"type": "http", "base_url": url, "api_key": "wrong"}))
        good_client = HttpBridge(validate_bridge_config({"type": "http", "base_url": url, "api_key": "tok-abc"}))
        try:
            unauth = bad_client.show()
            self.assertEqual(unauth.payload["status"], "error")
            self.assertEqual(unauth.payload["code"], "unauthorized")
            with self.assertRaisesRegex(BridgeControlFault, "驱动器过流"):
                good_client.execute_actions([ActionCommand("c1", "move", {"position_m": [0.0, 0.3, 0.9]})])
        finally:
            bad_client.close()
            good_client.close()
            server.close()

    def test_http_warnings_appear_once_at_batch_top_level_and_keep_move_compact(self):
        backend = FakeRobotBridge(arms=("left", "right"), cameras=("head",))
        backend.next_action_warnings.append({"code": "grasp_slipped", "arm": "left", "message": "持物发生滑移"})
        server = BridgeHTTPServer(backend, host="127.0.0.1", port=0)
        url = server.start_background()
        http_bridge = HttpBridge(validate_bridge_config({"type": "http", "base_url": url}))
        try:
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
                    Decision(finish={"status": "completed"}),
                ]
            )
            with tempfile.TemporaryDirectory() as tmp:
                harness = Harness(http_bridge, gateway, DEFAULTS, EventLog(), skills_dir=Path(tmp))
                with redirect_stdout(io.StringIO()):
                    result = harness.run_task("HTTP 警告去重测试")
            self.assertTrue(result["success"])
            turn0 = gateway.seen_contexts[1]["turns"][0]
            self.assertEqual(turn0.result["status"], "warning")
            self.assertEqual(turn0.result["stopped_at_step"], 0)
            self.assertEqual(
                turn0.result["warnings"],
                [{"code": "grasp_slipped", "arm": "left", "message": "持物发生滑移"}],
            )
            move_fb = turn0.result["feedback"][0]
            self.assertNotIn("warnings", move_fb)
            self.assertNotIn("steps_used", move_fb)
            self.assertNotIn("reached", move_fb)
            self.assertIn("actual", move_fb)
        finally:
            http_bridge.close()
            server.close()


if __name__ == "__main__":
    unittest.main()
