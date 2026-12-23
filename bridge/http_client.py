"""HTTP/JSON RobotBridge client for cross-process simulators and real-world robot backends."""

from __future__ import annotations

import base64
from pathlib import Path
import time

import httpx

from .base import RobotBridge
from .protocol import (
    ActionCommand,
    BridgeControlFault,
    BridgeError,
    BridgeTaskTimeout,
    BridgeUserStop,
    ToolResult,
    error_payload,
    strict_json,
)


def _decode_images(data: dict) -> tuple[bytes, ...]:
    images: list[bytes] = []
    if isinstance(data.get("images_b64"), list):
        for item in data["images_b64"]:
            if isinstance(item, str) and item:
                images.append(base64.b64decode(item))
    elif isinstance(data.get("image_b64"), str) and data["image_b64"]:
        images.append(base64.b64decode(data["image_b64"]))
    return tuple(images)


def _extract_result(data: dict) -> ToolResult:
    images = _decode_images(data)
    warnings = tuple(data.get("warnings") or ()) if isinstance(data.get("warnings"), list) else ()
    payload = {k: v for k, v in data.items() if k not in ("images_b64", "image_b64", "warnings")}
    return ToolResult(payload=payload, images=images, warnings=warnings)


class HttpBridge(RobotBridge):
    """Standard HTTP/JSON bridge client matching the RobotBridge Wire Protocol."""

    supports_get_info = True
    supports_locate = True
    supports_measure = False
    supports_wait = True
    supports_evaluation = False

    def __init__(self, bridge_config: dict, *, stop_file=None, stop_requested=None):
        self.config = bridge_config
        self.base_url = bridge_config["base_url"].rstrip("/")
        self.api_key = bridge_config.get("api_key", "")
        self.stop_file = Path(stop_file) if stop_file else None
        self.stop_requested = stop_requested
        self._deadline: float | None = None
        self._supports_actions_endpoint = True
        self._supports_evaluation_endpoint = True
        self._supports_wait_endpoint = True

        headers = {"Content-Type": "application/json", **bridge_config.get("headers", {})}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(
                bridge_config["request_timeout_s"],
                connect=bridge_config["connect_timeout_s"],
            ),
            trust_env=False,
            follow_redirects=False,
        )
        # Dedicated client for urgent emergency_stop so it is never blocked by an active move/grip call.
        self._stop_client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(
                bridge_config["stop_timeout_s"],
                connect=min(bridge_config["connect_timeout_s"], bridge_config["stop_timeout_s"]),
            ),
            trust_env=False,
            follow_redirects=False,
        )

    @property
    def secrets(self) -> tuple[str, ...]:
        return (self.api_key,) if self.api_key else ()

    def _parse_response(self, response: httpx.Response, *, allow_404: bool = False) -> dict | None:
        if allow_404 and response.status_code in (404, 405, 501):
            return None
        try:
            body = strict_json(response.text) if response.text.strip() else {}
        except ValueError as exc:
            raise BridgeError(f"后端返回非 JSON 响应（HTTP {response.status_code}）") from exc
        if not isinstance(body, dict):
            raise BridgeError(f"后端响应必须是 JSON 对象（HTTP {response.status_code}）")
        if response.status_code == 409 or body.get("fault") == "control_fault":
            raise BridgeControlFault(body.get("message") or f"后端控制故障（HTTP {response.status_code}）")
        if response.status_code >= 500:
            raise BridgeControlFault(body.get("message") or f"后端服务异常（HTTP {response.status_code}）")
        if response.status_code >= 400:
            return error_payload(
                body.get("code") or f"http_{response.status_code}",
                body.get("message") or f"Backend returned HTTP {response.status_code}",
            )
        return body

    def _post(self, path: str, payload: dict, *, allow_404: bool = False) -> dict | None:
        self.check_abort()
        try:
            response = self._client.post(path, json=payload)
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            raise BridgeControlFault(f"后端通信失败（{path}）：{exc}") from exc
        return self._parse_response(response, allow_404=allow_404)

    def _get(self, path: str, *, allow_404: bool = False) -> dict | None:
        self.check_abort()
        try:
            response = self._client.get(path)
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            raise BridgeControlFault(f"后端通信失败（{path}）：{exc}") from exc
        return self._parse_response(response, allow_404=allow_404)

    # --- Core RobotBridge tool methods ---

    @staticmethod
    def _attach_meta(body: dict, *, call_id=None, batch_id=None, step=None, task_id=None) -> dict:
        if call_id is not None:
            body["call_id"] = call_id
        if batch_id is not None:
            body["batch_id"] = batch_id
        if step is not None:
            body["step"] = step
        if task_id is not None:
            body["task_id"] = task_id
        return body

    def get_info(
        self,
        scope: str = "all",
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        body = self._attach_meta({"scope": scope}, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
        data = self._post("/tools/get_info", body, allow_404=True)
        if data is None:
            self.supports_get_info = False
            return ToolResult(error_payload("unsupported_tool", "Current HTTP backend does not support /tools/get_info"))
        caps = (data.get("static") or {}).get("capabilities") or {}
        if "locate" in caps:
            self.supports_locate = bool(caps["locate"])
        if "measure" in caps:
            self.supports_measure = bool(caps["measure"])
        if "wait" in caps:
            self.supports_wait = bool(caps["wait"])
        if "evaluation" in caps:
            self.supports_evaluation = bool(caps["evaluation"])
        return _extract_result(data)

    def show(
        self,
        camera: str | None = None,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        body: dict = {}
        if camera is not None:
            body["camera"] = camera
        self._attach_meta(body, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
        data = self._post("/tools/show", body)
        return _extract_result(data)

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
        body: dict = {"query": query}
        if camera is not None:
            body["camera"] = camera
        self._attach_meta(body, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
        data = self._post("/tools/locate", body)
        return _extract_result(data)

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
        body: dict = {"annotate": bool(annotate)}
        if points is not None:
            body["points"] = points
        if vectors is not None:
            body["vectors"] = vectors
        if camera is not None:
            body["camera"] = camera
        self._attach_meta(body, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
        data = self._post("/tools/measure", body, allow_404=True)
        if data is None:
            self.supports_measure = False
            return ToolResult(error_payload("unsupported_tool", "Current HTTP backend does not support /tools/measure"))
        return _extract_result(data)

    def wait(
        self,
        seconds: float,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        if not self._supports_wait_endpoint:
            return super().wait(seconds, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
        body = self._attach_meta(
            {"seconds": float(seconds)},
            call_id=call_id,
            batch_id=batch_id,
            step=step,
            task_id=task_id,
        )
        data = self._post("/tools/wait", body, allow_404=True)
        if data is None:
            self._supports_wait_endpoint = False
            return super().wait(seconds, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
        return _extract_result(data)

    def move(
        self,
        arguments: dict,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        body = self._attach_meta(
            {"arguments": arguments}, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id
        )
        data = self._post("/tools/move", body)
        return _extract_result(data)

    def grip(
        self,
        arguments: dict,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        body = self._attach_meta(
            {"arguments": arguments}, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id
        )
        data = self._post("/tools/grip", body)
        return _extract_result(data)

    def execute_actions(
        self,
        actions: list[ActionCommand],
        *,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> list[ToolResult]:
        if len(actions) == 1 or not self._supports_actions_endpoint:
            return super().execute_actions(actions, batch_id=batch_id, step=step, task_id=task_id)
        body: dict = {
            "actions": [
                {
                    "call_id": cmd.call_id,
                    "tool": cmd.tool,
                    "arguments": cmd.arguments,
                    **({"batch_id": cmd.batch_id} if cmd.batch_id is not None else {}),
                    **({"step": cmd.step} if cmd.step is not None else {}),
                }
                for cmd in actions
            ],
        }
        self._attach_meta(body, batch_id=batch_id, step=step, task_id=task_id)
        data = self._post("/tools/actions", body, allow_404=True)
        if data is None:
            self._supports_actions_endpoint = False
            return super().execute_actions(actions, batch_id=batch_id, step=step, task_id=task_id)
        if data.get("status") == "error" and "results" not in data:
            return [ToolResult(data) for _ in actions]
        raw_results = data.get("results")
        if not isinstance(raw_results, list) or len(raw_results) != len(actions):
            raise BridgeControlFault("后端 /tools/actions 返回的 results 数量与请求不匹配")
        return [_extract_result(item) for item in raw_results]

    # --- Lifecycle, safety, and optional endpoints ---

    def begin_task(self, task_id: str, task: str, *, deadline_s: float | None = None) -> dict:
        self._deadline = time.monotonic() + deadline_s if deadline_s is not None else None
        data = self._post(
            "/lifecycle/begin_task",
            {"task_id": task_id, "task": task, "deadline_s": deadline_s},
            allow_404=True,
        )
        return data or {}

    def end_task(self, task_id: str) -> dict:
        self._deadline = None
        data = self._post("/lifecycle/end_task", {"task_id": task_id}, allow_404=True)
        return data or {}

    def begin_step(self, batch_id: int | None = None, step: int = 0, *, shared_snapshot: bool = False) -> None:
        self._post(
            "/lifecycle/begin_step",
            {"batch_id": batch_id, "step": step, "shared_snapshot": shared_snapshot},
            allow_404=True,
        )

    def end_step(self) -> None:
        self._post("/lifecycle/end_step", {}, allow_404=True)

    def evaluate_task(self, task_id: str) -> dict | None:
        if not self._supports_evaluation_endpoint:
            return None
        data = self._get(f"/evaluation?task_id={task_id}", allow_404=True)
        if data is None:
            self._supports_evaluation_endpoint = False
            return None
        return data.get("evaluation")

    def poll_warnings(self) -> list[dict]:
        # HTTP backends attach warnings directly inside tool receipts; no extra polling needed.
        return []

    def check_abort(self) -> None:
        if self.stop_requested is not None and self.stop_requested():
            raise BridgeUserStop("Interrupted")
        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise BridgeTaskTimeout("任务超过总墙钟期限")
        if self.stop_file and self.stop_file.exists():
            raise BridgeUserStop("检测到停止文件")

    def emergency_stop(self, reason: str = "") -> dict:
        try:
            response = self._stop_client.post("/emergency_stop", json={"reason": reason})
            if response.status_code < 400 and response.text.strip():
                return strict_json(response.text)
            return {"status": "ok", "http_status": response.status_code}
        except Exception as exc:
            return {"status": "error", "message": str(exc)}

    def summary_label(self) -> str:
        return f"http · {self.base_url}"

    def close(self) -> None:
        self._client.close()
        self._stop_client.close()
