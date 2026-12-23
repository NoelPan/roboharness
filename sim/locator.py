"""Vision-language instance locator owned by the MuJoCo simulation backend."""

from __future__ import annotations

import base64
from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import queue
import re
import threading
import time

import httpx

from bridge.protocol import ProtocolError, SELECTION, compact, strict_json, validate


LOCATOR_PROMPT = """## Task & Images
Given `query` (a short noun phrase for a single object category), identify all visible matching instances in the current frame, choosing only from `visible_ids`.
- Both images come from the same camera and `snapshot_id`, in order: (1) raw RGB image, (2) annotated image with instance IDs and white leader lines.
- Recognize objects from the raw image, then follow each white leader line in the annotated image to its white dot anchor to confirm the corresponding ID (label boxes may be shifted to avoid overlap; do not rely on the text box center).
- Return `not_found` directly if `visible_ids` is empty. The system estimates 3D geometry from the visible point cloud of the selected IDs in the same snapshot.

## Status Rules (`status`)
- `found`: all visible matches are confirmed (may be multiple); `matches` has 1 item and `unresolved` is empty.
- `partial`: some matches are confirmed and some candidates remain unresolved; put confirmed IDs in `matches` and descriptions of unresolved items in `unresolved`.
- `ambiguous`: candidates cannot be distinguished; list at least 2 candidate IDs in `ids`.
- `not_found`: no matching instances; `matches` is an empty array.

## Output Format & Examples
- Schema: `{status:"found"|"partial"|"ambiguous"|"not_found", matches:[{description:str, ids:[str]}], unresolved:[str]}` (`matches` has at most 1 item, `ids` deduplicated)
- Multiple instances: `{"status":"found","matches":[{"description":"pen","ids":["obj-2","obj-3"]}],"unresolved":[]}`
- Not found: `{"status":"not_found","matches":[],"unresolved":[]}`

## Strict Output Constraints
Your entire reply must be a single directly parseable JSON object (starting with {, ending with }, double-quoted, no Markdown fences, extra text, comments, duplicate keys, or trailing commas), strictly conforming to the specified fields, types, required keys, and enum values."""

_JSON_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*)\r?\n```", re.IGNORECASE | re.DOTALL)


class LocatorError(RuntimeError):
    pass


def _decode_json(text: str):
    if not isinstance(text, str):
        raise ProtocolError("Locator model output is missing")
    text = text.strip().removeprefix("﻿").strip()
    if text.startswith("<think>"):
        _, close_tag, remainder = text.partition("</think>")
        if close_tag:
            text = remainder.strip()
    if len(text) > 32768:
        raise ProtocolError("Locator model output exceeds the length limit")
    fenced = _JSON_FENCE.fullmatch(text)
    if fenced:
        text = fenced[1]
    try:
        value = strict_json(text)
        json.dumps(value, allow_nan=False)
        return value
    except (ValueError, RecursionError) as exc:
        raise ProtocolError("Locator model output could not be parsed as JSON") from exc


def _redact(text: str, secret: str) -> str:
    if secret:
        text = text.replace(secret, "[REDACTED]")
    return re.sub(r"[\x00-\x1f\x7f]+", " ", text)


class LocatorClient:
    """HTTP client calling the configured VLM to select visible instance IDs."""

    def __init__(self, provider: dict):
        self.provider = dict(provider)
        self._client: httpx.Client | None = None
        self._lock = threading.Lock()

    @property
    def model(self) -> str:
        return self.provider.get("model", "")

    @property
    def uses_responses(self) -> bool:
        return self.provider.get("wire_api") == "responses"

    def _get_client(self) -> httpx.Client:
        with self._lock:
            if self._client is None or self._client.is_closed:
                timeout = httpx.Timeout(
                    self.provider["request_deadline_s"],
                    connect=self.provider["connect_timeout_s"],
                )
                self._client = httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False)
            return self._client

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    def _message(self, role: str, text: str, images: tuple[bytes, ...] = ()) -> dict:
        if self.uses_responses:
            parts = [{"type": "input_text", "text": text}]
        else:
            parts = [{"type": "text", "text": text}]
        for jpeg in images:
            url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
            if self.uses_responses:
                parts.append({"type": "input_image", "image_url": url, "detail": "auto"})
            else:
                parts.append({"type": "image_url", "image_url": {"url": url}})
        return {"role": role, "content": parts}

    def build_body(self, request: dict) -> dict:
        payload = {name: request[name] for name in ("query", "snapshot_id") if name in request}
        messages = []
        for camera, view in request["views"].items():
            messages.append(
                self._message("user", compact({"camera": camera, "visible_ids": view.visible}), (view.rgb, view.annotated))
            )
        messages.append(self._message("user", compact(payload)))
        provider = self.provider
        model = provider["model"]
        mode = provider["response_mode"]
        if mode == "tools":
            mode = "json_schema"
        if self.uses_responses:
            body = {
                "model": model,
                "instructions": LOCATOR_PROMPT,
                "input": messages,
                "store": False,
                "max_output_tokens": provider["output_tokens"],
            }
        else:
            body = {
                "model": model,
                "messages": [{"role": "system", "content": LOCATOR_PROMPT}, *messages],
                provider["output_token_parameter"]: provider["output_tokens"],
            }
        if provider.get("temperature") is not None:
            body["temperature"] = provider["temperature"]
        if (effort := provider.get("reasoning_effort")) is not None:
            if self.uses_responses:
                body["reasoning"] = {"effort": effort}
            else:
                body["reasoning_effort"] = effort
        cache_key = provider.get("prompt_cache_key")
        if cache_key == "auto":
            body["prompt_cache_key"] = f"locator:{model}"
        elif cache_key:
            body["prompt_cache_key"] = cache_key
        if mode in ("json_schema", "json_object"):
            reply_format = {"type": mode}
            if mode == "json_schema":
                descriptor = {"name": "model_output", "schema": SELECTION, "strict": False}
                reply_format.update(descriptor if self.uses_responses else {"json_schema": descriptor})
            if self.uses_responses:
                body["text"] = {"format": reply_format}
            else:
                body["response_format"] = reply_format
        return body

    def select(self, request: dict, *, check_abort=None, idle_tick=None) -> dict:
        """Select visible instance IDs while keeping the simulation alive via `idle_tick`."""
        body = self.build_body(request)
        endpoint = "responses" if self.uses_responses else "chat/completions"
        url = self.provider["base_url"].rstrip("/") + "/" + endpoint
        deadline = time.monotonic() + self.provider["request_deadline_s"]
        canceled = threading.Event()
        result_queue: queue.Queue = queue.Queue(maxsize=1)

        def worker():
            try:
                value = self._send(url, body, deadline, canceled)
            except Exception as exc:
                value = exc
            result_queue.put(value)

        thread = threading.Thread(target=worker, name="sim-locator-http", daemon=True)
        thread.start()
        try:
            while True:
                if check_abort is not None:
                    check_abort()
                if time.monotonic() >= deadline:
                    raise LocatorError("Locator model request timed out")
                try:
                    outcome = result_queue.get_nowait()
                except queue.Empty:
                    if idle_tick is not None:
                        idle_tick(0.02)
                    else:
                        time.sleep(0.02)
                    continue
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome
        finally:
            canceled.set()

    def _send(self, url: str, body: dict, deadline: float, cancel: threading.Event) -> dict:
        provider = self.provider
        last_error = "Locator API call failed"
        transport_failures = 0
        requested_json_again = False
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or cancel.is_set():
                raise LocatorError("Locator API request exceeded deadline or was canceled")
            retry_after = 0.2 * (transport_failures + 1)
            try:
                timeout = httpx.Timeout(remaining, connect=min(remaining, provider["connect_timeout_s"]))
                client = self._get_client()
                req = client.build_request(
                    "POST",
                    url,
                    json=body,
                    headers={
                        "Authorization": "Bearer " + provider["api_key"],
                        "Content-Type": "application/json",
                    },
                    timeout=timeout,
                )
                with closing(client.send(req, stream=True)) as response:
                    raw = bytearray()
                    for chunk in response.iter_bytes():
                        if cancel.is_set() or time.monotonic() > deadline:
                            raise LocatorError("Locator API request exceeded deadline or was canceled")
                        raw.extend(chunk)
                        if len(raw) > 1024 * 1024:
                            raise LocatorError("Locator API response exceeded 1 MiB limit")
                    if response.status_code >= 300:
                        code = response.status_code
                        last_error = f"Locator API returned HTTP {code}"
                        if code not in (408, 429, 500, 502, 503, 504):
                            raise LocatorError(f"{last_error}: {self._error_message(raw)}")
                        retry_after = self._retry_delay(response.headers.get("Retry-After"), retry_after)
                    else:
                        try:
                            decoded = strict_json(raw.decode("utf-8"))
                            if not isinstance(decoded, dict):
                                raise ValueError("API response must be a JSON object")
                            return self._parse(decoded)
                        except ProtocolError as exc:
                            if requested_json_again:
                                raise LocatorError(str(exc)) from exc
                            requested_json_again = True
                            field = "input" if self.uses_responses else "messages"
                            correction = self._message("user", "Previous reply could not be parsed. Output only a valid JSON object.")
                            body = {**body, field: [*body[field], correction]}
                            continue
                        except (ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError) as exc:
                            raise LocatorError(f"Invalid locator API response format: {exc}") from exc
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError):
                last_error = "Locator API connection/read timeout or network failure"
            transport_failures += 1
            if transport_failures > provider["max_transport_retries"]:
                break
            remaining = deadline - time.monotonic()
            if retry_after >= remaining or cancel.wait(max(0, retry_after)):
                raise LocatorError("Locator API retry exceeded deadline or was canceled")
        raise LocatorError(last_error + "; transport retry budget exhausted")

    def _parse(self, response: dict) -> dict:
        if self.uses_responses:
            if response.get("status") != "completed":
                raise ProtocolError("Responses output incomplete")
            parts = [part for item in response["output"] if item["type"] == "message" for part in item["content"]]
            if any(part["type"] == "refusal" for part in parts):
                raise LocatorError("Locator model refused the request")
            text = "".join(part["text"] for part in parts if part["type"] == "output_text")
        else:
            choices = response["choices"]
            if len(choices) != 1 or choices[0]["finish_reason"] != "stop":
                raise ProtocolError("Locator model must return one complete response")
            message = choices[0]["message"]
            if message.get("refusal"):
                raise LocatorError("Locator model refused the request")
            text = message.get("content")
            if isinstance(text, list):
                text = "".join(part["text"] for part in text if part["type"] == "text")
        value = _decode_json(text)
        return validate(value, SELECTION)

    def _error_message(self, raw: bytearray) -> str:
        try:
            error = json.loads(raw).get("error", {})
            message = error.get("message", "") if isinstance(error, dict) else str(error)
            return _redact(str(message), self.provider.get("api_key", ""))[:300]
        except (ValueError, AttributeError):
            return "Non-JSON error response"

    @staticmethod
    def _retry_delay(header: str | None, default: float) -> float:
        if not header:
            return default
        try:
            value = float(header)
            if 0 <= value < 3600:
                return value
        except ValueError:
            try:
                return max(0.0, (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds())
            except (ValueError, TypeError, OverflowError):
                pass
        return default


class DemoLocator:
    """Offline rule-based instance selector for `--demo` mode."""

    def __init__(self, named_ids: dict[str, str]):
        self.ids = dict(named_ids)

    def select(self, request: dict, **_kwargs) -> dict:
        query = request["query"]
        visible = {key for view in request["views"].values() for key in view.visible}
        categories = {
            "cube": [name for name in self.ids if name == "cube" or name.startswith("cube_")],
            "方块": [name for name in self.ids if name == "cube" or name.startswith("cube_")],
            "red cube": ("cube_red",),
            "红色方块": ("cube_red",),
            "green cube": ("cube_green",),
            "绿色方块": ("cube_green",),
            "blue cube": ("cube_blue",),
            "蓝色方块": ("cube_blue",),
            "teal box": ("bin_square_teal",),
            "青绿色盒子": ("bin_square_teal",),
            "container": tuple(name for name in self.ids if name == "box" or name.startswith("bin_")),
            "容器": tuple(name for name in self.ids if name == "box" or name.startswith("bin_")),
            "pen": tuple(name for name in self.ids if name.startswith("pen_")),
            "笔": tuple(name for name in self.ids if name.startswith("pen_")),
            "pen holder": ("bin_pen_holder_brown",),
            "笔筒": ("bin_pen_holder_brown",),
            "yellow pen": ("pen_amber",),
            "黄色笔": ("pen_amber",),
            "purple pen": ("pen_purple",),
            "紫色笔": ("pen_purple",),
            "cyan pen": ("pen_cyan",),
            "青色笔": ("pen_cyan",),
            "key": ("key",),
            "钥匙": ("key",),
            "lock": ("lock",),
            "锁": ("lock",),
        }
        matches = [self.ids[name] for name in categories.get(query.lower(), categories.get(query, ())) if self.ids.get(name) in visible]
        return {
            "status": "found" if matches else "not_found",
            "matches": [{"description": query, "ids": matches}] if matches else [],
            "unresolved": [] if matches else [query],
        }
