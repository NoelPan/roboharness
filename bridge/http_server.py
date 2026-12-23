"""Reference HTTP/JSON server wrapping any RobotBridge implementation."""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from urllib.parse import parse_qs, urlsplit

from .base import RobotBridge
from .protocol import (
    ActionCommand,
    BridgeControlFault,
    BridgeError,
    ToolResult,
    error_payload,
    strict_json,
)


def _encode_result(result: ToolResult) -> dict:
    body = dict(result.payload)
    if result.images:
        body["images_b64"] = [base64.b64encode(img).decode("ascii") for img in result.images]
    if result.warnings and "warnings" not in body:
        body["warnings"] = list(result.warnings)
    return body


class BridgeHTTPServer:
    """Serve any `RobotBridge` instance over the standard HTTP/JSON Wire Protocol."""

    def __init__(self, bridge: RobotBridge, host: str = "127.0.0.1", port: int = 8765, *, api_key: str = ""):
        self.bridge = bridge
        self.api_key = api_key
        self._lock = threading.Lock()
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                pass

            def _send_json(self, status: int, body: dict):
                raw = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                if status >= 400:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except BrokenPipeError:
                    pass

            def _check_auth(self) -> bool:
                if not server_ref.api_key:
                    return True
                expected = f"Bearer {server_ref.api_key}"
                if self.headers.get("Authorization") != expected:
                    self._send_json(401, error_payload("unauthorized", "Missing or invalid Authorization Bearer token"))
                    return False
                return True

            def _read_json(self) -> dict:
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0:
                    return {}
                raw = self.rfile.read(length).decode("utf-8")
                value = strict_json(raw)
                if not isinstance(value, dict):
                    raise ValueError("Request body must be a JSON object")
                return value

            def do_GET(self):
                if not self._check_auth():
                    return
                parsed = urlsplit(self.path)
                path = parsed.path
                try:
                    if path == "/health":
                        self._send_json(200, {"status": "ok"})
                        return
                    if path == "/evaluation":
                        query = parse_qs(parsed.query)
                        task_id = (query.get("task_id") or [""])[0]
                        with server_ref._lock:
                            evaluation = server_ref.bridge.evaluate_task(task_id)
                        self._send_json(200, {"evaluation": evaluation})
                        return
                    self._send_json(404, error_payload("not_found", f"Unknown endpoint: {path}"))
                except BridgeControlFault as exc:
                    self._send_json(409, {"fault": "control_fault", "message": str(exc)})
                except Exception as exc:
                    self._send_json(500, error_payload("internal_error", str(exc)))

            def do_POST(self):
                if not self._check_auth():
                    return
                path = urlsplit(self.path).path
                try:
                    data = self._read_json()
                except ValueError as exc:
                    self._send_json(400, error_payload("invalid_json", str(exc)))
                    return
                try:
                    # Emergency stop intentionally bypasses the execution lock.
                    if path == "/emergency_stop":
                        res = server_ref.bridge.emergency_stop(data.get("reason", ""))
                        self._send_json(200, res)
                        return
                    with server_ref._lock:
                        if path == "/tools/get_info":
                            if not server_ref.bridge.supports_get_info:
                                self._send_json(404, error_payload("unsupported_tool", "get_info is not supported"))
                                return
                            result = server_ref.bridge.get_info(
                                data.get("scope", "all"),
                                call_id=data.get("call_id"),
                                batch_id=data.get("batch_id"),
                                step=data.get("step"),
                                task_id=data.get("task_id"),
                            )
                            self._send_json(200, _encode_result(result))
                            return
                        if path == "/tools/show":
                            result = server_ref.bridge.show(
                                data.get("camera"),
                                call_id=data.get("call_id"),
                                batch_id=data.get("batch_id"),
                                step=data.get("step"),
                                task_id=data.get("task_id"),
                            )
                            self._send_json(200, _encode_result(result))
                            return
                        if path == "/tools/locate":
                            result = server_ref.bridge.locate(
                                data.get("query", ""),
                                camera=data.get("camera"),
                                call_id=data.get("call_id"),
                                batch_id=data.get("batch_id"),
                                step=data.get("step"),
                                task_id=data.get("task_id"),
                            )
                            self._send_json(200, _encode_result(result))
                            return
                        if path == "/tools/measure":
                            if not server_ref.bridge.supports_measure:
                                self._send_json(404, error_payload("unsupported_tool", "measure is not supported"))
                                return
                            result = server_ref.bridge.measure(
                                data.get("points"),
                                camera=data.get("camera"),
                                vectors=data.get("vectors"),
                                annotate=bool(data.get("annotate", False)),
                                call_id=data.get("call_id"),
                                batch_id=data.get("batch_id"),
                                step=data.get("step"),
                                task_id=data.get("task_id"),
                            )
                            self._send_json(200, _encode_result(result))
                            return
                        if path == "/tools/wait":
                            if not server_ref.bridge.supports_wait:
                                self._send_json(404, error_payload("unsupported_tool", "wait is not supported"))
                                return
                            result = server_ref.bridge.wait(
                                data.get("seconds", 0.0),
                                call_id=data.get("call_id"),
                                batch_id=data.get("batch_id"),
                                step=data.get("step"),
                                task_id=data.get("task_id"),
                            )
                            self._send_json(200, _encode_result(result))
                            return
                        if path == "/tools/move":
                            result = server_ref.bridge.move(
                                data.get("arguments", {}),
                                call_id=data.get("call_id"),
                                batch_id=data.get("batch_id"),
                                step=data.get("step"),
                                task_id=data.get("task_id"),
                            )
                            self._send_json(200, _encode_result(result))
                            return
                        if path == "/tools/grip":
                            result = server_ref.bridge.grip(
                                data.get("arguments", {}),
                                call_id=data.get("call_id"),
                                batch_id=data.get("batch_id"),
                                step=data.get("step"),
                                task_id=data.get("task_id"),
                            )
                            self._send_json(200, _encode_result(result))
                            return
                        if path == "/tools/actions":
                            commands = [
                                ActionCommand(
                                    item["call_id"],
                                    item["tool"],
                                    item["arguments"],
                                    batch_id=item.get("batch_id"),
                                    step=item.get("step"),
                                )
                                for item in data.get("actions", ())
                            ]
                            results = server_ref.bridge.execute_actions(
                                commands,
                                batch_id=data.get("batch_id"),
                                step=data.get("step"),
                                task_id=data.get("task_id"),
                            )
                            self._send_json(200, {"results": [_encode_result(r) for r in results]})
                            return
                        if path == "/lifecycle/begin_task":
                            res = server_ref.bridge.begin_task(
                                data["task_id"], data["task"], deadline_s=data.get("deadline_s")
                            )
                            self._send_json(200, res)
                            return
                        if path == "/lifecycle/end_task":
                            res = server_ref.bridge.end_task(data["task_id"])
                            self._send_json(200, res)
                            return
                        if path == "/lifecycle/begin_step":
                            server_ref.bridge.begin_step(
                                data.get("batch_id"),
                                int(data.get("step", 0)),
                                shared_snapshot=bool(data.get("shared_snapshot", False)),
                            )
                            self._send_json(200, {"status": "ok"})
                            return
                        if path == "/lifecycle/end_step":
                            server_ref.bridge.end_step()
                            self._send_json(200, {"status": "ok"})
                            return
                    self._send_json(404, error_payload("not_found", f"Unknown endpoint: {path}"))
                except BridgeControlFault as exc:
                    self._send_json(409, {"fault": "control_fault", "message": str(exc)})
                except BridgeError as exc:
                    self._send_json(400, error_payload("bridge_error", str(exc)))
                except Exception as exc:
                    self._send_json(500, error_payload("internal_error", str(exc)))

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start_background(self) -> str:
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="bridge-http-server", daemon=True)
        self._thread.start()
        return self.url

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
