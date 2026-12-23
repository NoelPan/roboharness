"""Bounded multimodal transport for the backend-agnostic main model."""

from __future__ import annotations

import base64
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import queue
import re
import threading
import time
from urllib.parse import quote, urlsplit

import httpx

from bridge.protocol import (
    ProtocolError,
    ToolBatch,
    compact,
    compact_state,
    strict_json,
    validate,
)

from .config import DEFAULT_ACTION_MODE, SUPPORTED_ACTION_MODES, validate_provider
from .context import ContextStore, PendingCommit, state_changed
from .events import redact
from .prompt import build_system_prompt, json_retry_message, tool_calling_retry_message
from .protocol import (
    MAIN_OUTPUTS,
    MAIN_WIRE_SCHEMA,
    NATIVE_CODE_TOOLS,
    Decision,
    InvalidModelJSON,
    InvalidModelToolCall,
    NativeToolCall,
    decode,
    validate_native_tool_call,
)


def _safe_wire_arguments(raw_args: object) -> str:
    """Ensure replayed OpenAI tool-call arguments are always valid JSON strings."""
    if isinstance(raw_args, str):
        try:
            strict_json(raw_args)
            return raw_args
        except (ValueError, RecursionError):
            return compact({"_invalid_arguments": raw_args[:500]})
    try:
        return compact(raw_args)
    except (TypeError, ValueError, RecursionError):
        return "{}"


def main_history(turns, default_camera):
    history = []
    seen_cameras = set()
    for turn in reversed(turns):
        result = turn.result
        reports = (result or {}).get("feedback")
        stopped_at = (result or {}).get("stopped_at_step")
        removed = set()
        removed_call_ids = set()
        call_ids = turn.call_ids if len(turn.call_ids) == len(turn.batch.tools) else (None,) * len(turn.batch.tools)
        report_by_id = {
            r.get("call_id"): r
            for r in (reports or ())
            if isinstance(r, dict) and r.get("call_id") is not None
        }
        img_ids = getattr(turn, "image_call_ids", ())
        has_exact_img_ids = bool(img_ids) and len(img_ids) == len(turn.images)
        images_by_call_id: dict[int | None, list[bytes]] = {}
        if has_exact_img_ids:
            for cid, jpeg in zip(img_ids, turn.images):
                images_by_call_id.setdefault(cid, []).append(jpeg)

        for index, call in reversed(list(enumerate(turn.batch.tools))):
            if call["name"] != "show":
                continue
            if reports is None or (stopped_at is not None and call["steps"] > stopped_at):
                removed.add(index)
                if call_ids[index] is not None:
                    removed_call_ids.add(call_ids[index])
                continue
            cid = call_ids[index]
            rep = report_by_id.get(cid) if cid is not None else None
            # Only a successful show that actually retained an image supersedes earlier frames of the same camera.
            show_succeeded = (
                (rep is not None and rep.get("status") == "ok")
                if cid is not None
                else any(r.get("name") == "show" and r.get("status") == "ok" for r in reports)
            )
            if has_exact_img_ids and cid is not None and not images_by_call_id.get(cid):
                show_succeeded = False
            camera = call["arguments"].get("camera", default_camera)
            if camera in seen_cameras:
                removed.add(index)
                if cid is not None:
                    removed_call_ids.add(cid)
            elif show_succeeded:
                seen_cameras.add(camera)

        call_by_id = {
            call_id: call
            for call_id, call in zip(call_ids, turn.batch.tools)
            if call_id is not None
        }
        calls = [call for index, call in enumerate(turn.batch.tools) if index not in removed]

        if reports is not None:
            feedback, images = [], []
            if has_exact_img_ids:
                for report in reports:
                    cid = report.get("call_id")
                    if cid not in removed_call_ids:
                        feedback.append(report)
                        if cid in images_by_call_id:
                            images.extend(images_by_call_id[cid])
            else:
                attachments = iter(turn.images)
                for report in reports:
                    if report["name"] == "show":
                        has_image = report["status"] == "ok"
                    elif report["name"] == "measure" and report.get("status") != "error":
                        if "annotated" in report:
                            has_image = bool(report["annotated"])
                        else:
                            orig = call_by_id.get(report.get("call_id"))
                            has_image = bool(orig.get("arguments", {}).get("annotate", False)) if orig is not None else False
                    else:
                        has_image = False
                    image = next(attachments, None) if has_image else None
                    if report.get("call_id") not in removed_call_ids:
                        feedback.append(report)
                        if image is not None:
                            images.append(image)
            result = {**result, "feedback": feedback}
        else:
            images = turn.images
        history.append((turn.batch.batch_id, calls, result, images))
    return reversed(history)


class GatewayError(RuntimeError):
    def __init__(self, message, *, retry_decision=False):
        super().__init__(message)
        self.retry_decision = retry_decision


_GLUED_BOLD = re.compile(r"\*\*[ \t]*\*\*")
_BOLD_SPAN = re.compile(r"\*\*(.*?)\*\*")
ANTHROPIC_VERSION = "2023-06-01"
_RETRYABLE_HTTP_STATUS = frozenset((408, 429, 500, 502, 503, 504, 529))
_GEMINI_REFUSAL_REASONS = frozenset(("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY"))
_GEMINI_25_THINKING_BUDGETS = {"low": 1024, "medium": 8192, "high": 16384, "xhigh": 24576, "max": 32768}
_GEMINI_THINKING_LEVELS = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH", "xhigh": "HIGH", "max": "HIGH"}


def _with_anthropic_cache_breakpoint(messages: list[dict]) -> list[dict]:
    if not messages:
        return []
    last = messages[-1]
    if last.get("role") != "user":
        return list(messages)
    content = last.get("content")
    if isinstance(content, list) and content and isinstance(content[-1], dict):
        new_content = [*content[:-1], {**content[-1], "cache_control": {"type": "ephemeral"}}]
        return [*messages[:-1], {**last, "content": new_content}]
    if isinstance(content, str):
        new_content = [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]
        return [*messages[:-1], {**last, "content": new_content}]
    return list(messages)


def _gemini_thinking_config(model: str, effort: str) -> dict:
    lower = model.lower()
    if "2.5" in lower or "2.0" in lower:
        budget = _GEMINI_25_THINKING_BUDGETS[effort]
        if "flash" in lower:
            budget = min(budget, 24576)
        return {"includeThoughts": True, "thinkingBudget": budget}
    return {"includeThoughts": True, "thinkingLevel": _GEMINI_THINKING_LEVELS[effort]}


_GEMINI_UNSUPPORTED_SCHEMA_KEYS = frozenset(("additionalProperties", "minLength", "maxLength"))


def _gemini_tool_schema(schema: dict) -> dict:
    cleaned = {}
    for key, value in schema.items():
        if key in _GEMINI_UNSUPPORTED_SCHEMA_KEYS:
            continue
        if key == "properties" and isinstance(value, dict):
            cleaned[key] = {
                prop: _gemini_tool_schema(sub) if isinstance(sub, dict) else sub
                for prop, sub in value.items()
            }
        elif isinstance(value, dict):
            cleaned[key] = _gemini_tool_schema(value)
        elif isinstance(value, list):
            cleaned[key] = [_gemini_tool_schema(item) if isinstance(item, dict) else item for item in value]
        else:
            cleaned[key] = value
    return cleaned


def _clean_thinking_text(text: str) -> str:
    text = _GLUED_BOLD.sub("**\n**", text)
    text = _BOLD_SPAN.sub(r"\1", text).replace("**", "")
    lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if lines and lines[-1] == line:
            continue
        lines.append(line)
    return "\n".join(lines)


def _collect_text(parts, value):
    if isinstance(value, str):
        cleaned = _clean_thinking_text(value)
        if cleaned and cleaned not in parts:
            parts.append(cleaned)
    elif isinstance(value, list):
        for item in value:
            _collect_text(parts, item)
    elif isinstance(value, dict):
        kind = str(value.get("type") or "").lower()
        if "encrypted" in kind:
            return
        for key in ("thinking", "reasoning_content", "reasoning", "text", "summary"):
            if key in value:
                _collect_text(parts, value[key])


def extract_thinking(response: dict, *, uses_responses: bool = False, wire_api: str | None = None) -> str:
    """Extract readable plaintext thinking/summary from a provider response (ignoring encrypted payloads)."""
    api = wire_api or ("responses" if uses_responses else "chat_completions")
    parts: list[str] = []
    if api == "responses":
        for item in response.get("output") or ():
            if isinstance(item, dict) and item.get("type") == "reasoning":
                _collect_text(parts, item.get("summary"))
                _collect_text(parts, item.get("content"))
        return "\n".join(parts)

    if api == "anthropic":
        for block in response.get("content") or ():
            if isinstance(block, dict) and block.get("type") == "thinking":
                _collect_text(parts, block.get("thinking"))
        return "\n".join(parts)

    if api == "gemini":
        candidates = response.get("candidates") or ()
        if not candidates or not isinstance(candidates[0], dict):
            return ""
        content = candidates[0].get("content")
        if not isinstance(content, dict):
            return ""
        for part in content.get("parts") or ():
            if isinstance(part, dict) and part.get("thought") is True:
                _collect_text(parts, part.get("text"))
        return "\n".join(parts)

    choices = response.get("choices") or ()
    if not choices or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return ""
    for field in ("reasoning_content", "reasoning", "thinking", "reasoning_details"):
        if field in message:
            _collect_text(parts, message[field])
    content = message.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and str(part.get("type") or "").lower() in (
                "thinking",
                "reasoning",
                "thought",
                "reasoning_text",
                "summary_text",
            ):
                _collect_text(parts, part)
    elif isinstance(content, str):
        stripped = content.strip()
        if stripped.startswith("<think>"):
            thought, close_tag, _ = stripped[len("<think>"):].partition("</think>")
            if close_tag:
                _collect_text(parts, thought)
    return "\n".join(parts)


@dataclass
class ModelReply:
    value: object
    elapsed_s: float
    attempts: int
    usage: dict
    request_id: str | None
    thinking: str = ""


class PendingRequest:
    def __init__(self, target, deadline, *, on_result=None):
        self.deadline = deadline
        self.result = queue.Queue(maxsize=1)
        self.canceled = threading.Event()
        self.on_result = on_result

        def work():
            try:
                value = target(self.canceled)
            except Exception as exc:
                value = exc
            self.result.put(value)

        self.worker = threading.Thread(target=work, name="model-http", daemon=True)
        self.worker.start()

    def poll(self):
        try:
            result = self.result.get_nowait()
        except queue.Empty:
            return None
        if isinstance(result, Exception):
            raise result
        if self.on_result is not None:
            self.on_result()
        return result

    def cancel(self):
        self.canceled.set()


class ModelGateway:
    def __init__(self, provider, *, context_mode="full", action_mode=DEFAULT_ACTION_MODE):
        validate_provider(provider)
        self.provider = dict(provider)
        self.secrets = (self.provider["api_key"],)
        if context_mode not in ("full", "dynamic"):
            raise ValueError("context_mode 只支持 full / dynamic")
        if action_mode not in SUPPORTED_ACTION_MODES:
            raise ValueError(f"action_mode 只支持 {' / '.join(SUPPORTED_ACTION_MODES)}")
        self.full_context = context_mode == "full"
        self.action_mode = action_mode
        self.pending = None
        self.request_number = 0
        self._client_cache = None
        self._client_lock = threading.Lock()

    @property
    def model(self) -> str:
        return self.provider["model"]

    def _client(self):
        factory = httpx.Client
        with self._client_lock:
            cached = self._client_cache
            if cached is not None and cached[0] is factory and not cached[1].is_closed:
                return cached[1]
            if cached is not None:
                cached[1].close()
            default_timeout = httpx.Timeout(
                self.provider["request_deadline_s"],
                connect=self.provider["connect_timeout_s"],
            )
            client = factory(timeout=default_timeout, trust_env=False, follow_redirects=False)
            self._client_cache = (factory, client)
            return client

    def close(self):
        self.release()
        with self._client_lock:
            cached = self._client_cache
            self._client_cache = None
        if cached is not None:
            cached[1].close()

    def decide(self, context, tool_specs):
        store = ContextStore.for_context(context) if self.full_context else ContextStore.snapshot(context)
        body, pending_commit = self._build_main_with_commit(context, tool_specs, store)
        replay = [] if pending_commit is not None else None
        on_result = (lambda: store.commit(context, pending_commit, replay)) if pending_commit is not None else None
        return self._start(
            context["task_id"],
            body,
            replay=replay,
            on_result=on_result,
        )

    def _start(self, task_id, body, *, replay=None, on_result=None):
        if self.pending is not None:
            raise GatewayError("已有模型请求在途")
        self.request_number += 1
        batch_id = self.request_number
        url = self._endpoint_url()
        deadline = time.monotonic() + self.provider["request_deadline_s"]
        pending = PendingRequest(
            lambda cancel: self._send(url, body, deadline, cancel, batch_id, replay=replay),
            deadline,
            on_result=on_result,
        )
        pending.task_id, pending.batch_id, pending.role, pending.model = task_id, batch_id, "main", self.model
        self.pending = pending
        return pending

    def release(self):
        if self.pending:
            self.pending.cancel()
        self.pending = None

    @property
    def wire_api(self) -> str:
        return self.provider["wire_api"]

    def uses_responses(self):
        return self.wire_api == "responses"

    def _messages_field(self) -> str:
        if self.wire_api == "responses":
            return "input"
        if self.wire_api == "gemini":
            return "contents"
        return "messages"

    def _endpoint_url(self) -> str:
        base = self.provider["base_url"].rstrip("/")
        if self.wire_api == "responses":
            return f"{base}/responses"
        if self.wire_api == "anthropic":
            if base.endswith(("/v1", "/v1beta")):
                return f"{base}/messages"
            return f"{base}/v1/messages"
        if self.wire_api == "gemini":
            model_id = self.provider["model"].strip()
            if model_id.startswith("models/"):
                model_id = model_id[len("models/"):]
            quoted_model = quote(model_id, safe="-._~")
            prefix = f"{base}/v1beta" if not urlsplit(base).path.rstrip("/") else base
            return f"{prefix}/models/{quoted_model}:generateContent"
        return f"{base}/chat/completions"

    def _headers(self) -> dict[str, str]:
        api_key = self.provider["api_key"]
        if self.wire_api == "anthropic":
            return {
                "x-api-key": api_key,
                "anthropic-version": ANTHROPIC_VERSION,
                "Content-Type": "application/json",
            }
        if self.wire_api == "gemini":
            return {
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            }
        return {
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
        }

    @staticmethod
    def _encode_image_base64(jpeg: bytes, *, image_store=None) -> str:
        if image_store is not None:
            return image_store.encode_base64(jpeg)
        return base64.b64encode(jpeg).decode("ascii")

    def _message(self, role, text, images=(), *, image_store=None):
        api = self.wire_api
        if api == "gemini":
            wire_role = "model" if role == "assistant" else role
            parts = [{"text": text}]
            for jpeg in images:
                parts.append(
                    {
                        "inlineData": {
                            "mimeType": "image/jpeg",
                            "data": self._encode_image_base64(jpeg, image_store=image_store),
                        }
                    }
                )
            return {"role": wire_role, "parts": parts}
        if api == "anthropic":
            parts = [{"type": "text", "text": text}]
            for jpeg in images:
                parts.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": self._encode_image_base64(jpeg, image_store=image_store),
                        },
                    }
                )
            return {"role": role, "content": parts}
        responses = api == "responses"
        parts = [{"type": "input_text", "text": text}] if responses else [{"type": "text", "text": text}]
        for jpeg in images:
            url = (
                image_store.encode(jpeg)
                if image_store is not None
                else "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
            )
            if responses:
                parts.append({"type": "input_image", "image_url": url, "detail": "auto"})
            else:
                parts.append({"type": "image_url", "image_url": {"url": url}})
        return {"role": role, "content": parts}

    def _assistant_message(self, text: str) -> dict:
        if self.wire_api == "gemini":
            return {"role": "model", "parts": [{"text": text}]}
        if self.wire_api == "anthropic":
            return {"role": "assistant", "content": [{"type": "text", "text": text}]}
        return {"role": "assistant", "content": text}

    def _assistant_tool_call_message(self, tool_call: NativeToolCall) -> dict:
        api = self.wire_api
        if api == "gemini":
            fc: dict = {"name": tool_call.name, "args": dict(tool_call.arguments)}
            if tool_call.raw_id:
                fc["id"] = tool_call.raw_id
            part: dict = {"functionCall": fc}
            if tool_call.thought_signature:
                part["thoughtSignature"] = tool_call.thought_signature
            return {"role": "model", "parts": [part]}
        if api == "anthropic":
            return {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": tool_call.id,
                        "name": tool_call.name,
                        "input": dict(tool_call.arguments),
                    }
                ],
            }
        if api == "responses":
            return {
                "type": "function_call",
                "call_id": tool_call.id,
                "name": tool_call.name,
                "arguments": compact(tool_call.arguments),
            }
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {"name": tool_call.name, "arguments": compact(tool_call.arguments)},
                }
            ],
        }

    def _tool_result_messages(
        self,
        tool_call: NativeToolCall,
        receipt_payload: dict,
        extra_payload: dict | None,
        images=(),
        *,
        image_store=None,
    ) -> list[dict]:
        api = self.wire_api
        if api == "anthropic":
            tool_result_content: list[dict] = [{"type": "text", "text": compact(receipt_payload)}]
            for jpeg in images:
                tool_result_content.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": self._encode_image_base64(jpeg, image_store=image_store),
                        },
                    }
                )
            content_blocks: list[dict] = [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_call.id,
                    "content": tool_result_content,
                }
            ]
            if extra_payload:
                content_blocks.append({"type": "text", "text": compact(extra_payload)})
            return [{"role": "user", "content": content_blocks}]
        if api == "gemini":
            response_obj = receipt_payload if isinstance(receipt_payload, dict) else {"value": receipt_payload}
            fr: dict = {"name": tool_call.name, "response": response_obj}
            if tool_call.raw_id:
                fr["id"] = tool_call.raw_id
            parts: list[dict] = [{"functionResponse": fr}]
            if extra_payload:
                parts.append({"text": compact(extra_payload)})
            for jpeg in images:
                parts.append(
                    {
                        "inlineData": {
                            "mimeType": "image/jpeg",
                            "data": self._encode_image_base64(jpeg, image_store=image_store),
                        }
                    }
                )
            return [{"role": "user", "parts": parts}]
        if api == "responses":
            out = [{"type": "function_call_output", "call_id": tool_call.id, "output": compact(receipt_payload)}]
            if images or extra_payload:
                out.append(
                    self._message(
                        "user",
                        compact(extra_payload) if extra_payload else "Observation image(s) attached.",
                        images,
                        image_store=image_store,
                    )
                )
            return out
        out = [{"role": "tool", "tool_call_id": tool_call.id, "content": compact(receipt_payload)}]
        if images or extra_payload:
            out.append(
                self._message(
                    "user",
                    compact(extra_payload) if extra_payload else "Observation image(s) attached.",
                    images,
                    image_store=image_store,
                )
            )
        return out

    def _tool_error_retry_messages(self, tool_calls: tuple[tuple[str, str], ...], retry_text: str) -> list[dict]:
        api = self.wire_api
        error_obj = {"status": "error", "message": retry_text}
        if api == "anthropic":
            return [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": cid,
                            "is_error": True,
                            "content": [{"type": "text", "text": retry_text}],
                        }
                        for cid, _cname in tool_calls
                    ],
                }
            ]
        if api == "gemini":
            return [
                {
                    "role": "user",
                    "parts": [
                        {"functionResponse": {"name": cname, "response": error_obj}}
                        for _cid, cname in tool_calls
                    ],
                }
            ]
        encoded = compact(error_obj)
        if api == "responses":
            return [{"type": "function_call_output", "call_id": cid, "output": encoded} for cid, _cname in tool_calls]
        return [{"role": "tool", "tool_call_id": cid, "content": encoded} for cid, _cname in tool_calls]

    def _body(self, instructions, messages, mode, schema=None, *, cache_scope=None):
        provider = self.provider
        model = provider["model"]
        api = self.wire_api
        if self.action_mode == "tool_calling":
            mode = "plain_text"
        if api == "anthropic":
            use_cache = self.full_context or bool(provider.get("prompt_cache_key"))
            system = (
                [{"type": "text", "text": instructions, "cache_control": {"type": "ephemeral"}}]
                if use_cache
                else instructions
            )
            wire_messages = _with_anthropic_cache_breakpoint(messages) if self.full_context else list(messages)
            body = {
                "model": model,
                "max_tokens": provider["output_tokens"],
                "system": system,
                "messages": wire_messages,
            }
            if provider["temperature"] is not None:
                body["temperature"] = provider["temperature"]
            output_config = {}
            if (reasoning_effort := provider.get("reasoning_effort")) is not None:
                body["thinking"] = {"type": "adaptive", "display": "summarized"}
                output_config["effort"] = reasoning_effort
            if mode == "json_schema" and schema is not None:
                output_config["format"] = {"type": "json_schema", "schema": schema}
            if output_config:
                body["output_config"] = output_config
            if self.action_mode == "tool_calling":
                body["tools"] = [
                    {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                    for t in NATIVE_CODE_TOOLS
                ]
                body["tool_choice"] = (
                    {"type": "auto", "disable_parallel_tool_use": True}
                    if "thinking" in body
                    else {"type": "any", "disable_parallel_tool_use": True}
                )
            return body

        if api == "gemini":
            generation_config = {"maxOutputTokens": provider["output_tokens"]}
            if provider["temperature"] is not None:
                generation_config["temperature"] = provider["temperature"]
            if (reasoning_effort := provider.get("reasoning_effort")) is not None:
                generation_config["thinkingConfig"] = _gemini_thinking_config(model, reasoning_effort)
            if mode in ("json_schema", "json_object"):
                generation_config["responseMimeType"] = "application/json"
                if mode == "json_schema" and schema is not None:
                    generation_config["responseJsonSchema"] = schema
            body = {
                "systemInstruction": {"parts": [{"text": instructions}]},
                "contents": list(messages),
                "generationConfig": generation_config,
            }
            if self.action_mode == "tool_calling":
                body["tools"] = [
                    {
                        "functionDeclarations": [
                            {
                                "name": t["name"],
                                "description": t["description"],
                                "parameters": _gemini_tool_schema(t["parameters"]),
                            }
                            for t in NATIVE_CODE_TOOLS
                        ]
                    }
                ]
                body["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}
            return body

        responses = api == "responses"
        if responses:
            body = {
                "model": model,
                "instructions": instructions,
                "input": messages,
                "store": False,
                "max_output_tokens": provider["output_tokens"],
            }
        else:
            body = {
                "model": model,
                "messages": [{"role": "system", "content": instructions}, *messages],
                provider["output_token_parameter"]: provider["output_tokens"],
            }
        if provider["temperature"] is not None:
            body["temperature"] = provider["temperature"]
        if (reasoning_effort := provider.get("reasoning_effort")) is not None:
            if responses:
                body["reasoning"] = {"effort": reasoning_effort, "summary": "auto"}
            else:
                body["reasoning_effort"] = reasoning_effort
        cache_key = provider.get("prompt_cache_key")
        if cache_key == "auto":
            body["prompt_cache_key"] = f"main:{cache_scope or model}"
        elif cache_key:
            body["prompt_cache_key"] = cache_key
        if self.action_mode == "tool_calling":
            if responses:
                body["tools"] = [
                    {
                        "type": "function",
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["parameters"],
                        "strict": False,
                    }
                    for t in NATIVE_CODE_TOOLS
                ]
            else:
                body["tools"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": t["name"],
                            "description": t["description"],
                            "parameters": t["parameters"],
                        },
                    }
                    for t in NATIVE_CODE_TOOLS
                ]
            body["tool_choice"] = "required"
            body["parallel_tool_calls"] = False
        if mode in ("json_schema", "json_object"):
            reply_format = {"type": mode}
            if mode == "json_schema":
                descriptor = {"name": "model_output", "schema": schema, "strict": False}
                reply_format.update(descriptor if responses else {"json_schema": descriptor})
            if responses:
                body["text"] = {"format": reply_format}
            else:
                body["response_format"] = reply_format
        return body

    def build_main(self, context, tool_specs):
        store = ContextStore.snapshot(context)
        body, _ = self._build_main_with_commit(context, tool_specs, store)
        return body

    def _build_main_with_commit(self, context, tool_specs, store):
        if self.action_mode == "tool_calling":
            mode = "plain_text"
        else:
            mode = self.provider["response_mode"]
            if mode == "tools":
                mode = "json_object"
        static_info = context.get("static_info") or {}
        instructions = build_system_prompt(
            static_info,
            tool_specs,
            full_context=self.full_context,
            action_mode=self.action_mode,
        )
        has_previous = store.has_history
        state = {}
        sent_state = None
        guidance_count = len(context.get("user_guidance", ()))
        if "remaining_decisions" in context and context["remaining_decisions"] is not None:
            state["remaining_decisions"] = context["remaining_decisions"]
        if context.get("state") is not None:
            compacted = compact_state(context["state"])
            force_state = bool(context.get("force_state"))
            if force_state or not (self.full_context and has_previous) or state_changed(store.sent_state, compacted):
                state["state"] = compacted
                sent_state = compacted
        elif not self.full_context and context.get("initial_state") is not None:
            state["state"] = compact_state(context["initial_state"])
        has_initial_images = bool(context.get("images") or (not self.full_context and context.get("initial_images")))
        if not (self.full_context and has_previous) and has_initial_images and static_info.get("default_camera"):
            state["camera"] = static_info["default_camera"]
        guidance = context.get("user_guidance", ())
        start = max(store.sent_guidance, context.get("sent_guidance", 0)) if self.full_context else 0
        if new_guidance := guidance[start:]:
            state["user_guidance"] = new_guidance
        if discarded := context.get("discarded_decision"):
            state["discarded_decision"] = discarded
        payload = {"task": context["task"], **state}
        skills_snapshot = None
        if "skills" in context:
            skills = context["skills"]
            skills_snapshot = dict(skills)
            if not self.full_context:
                payload["skills"] = skills
            elif not has_previous:
                if skills:
                    payload["skills"] = skills
            else:
                if patch := store.skills_delta(skills):
                    state["skills_patch"] = patch
        if self.full_context:
            messages = self._full_messages(context, payload, state, store)
        else:
            messages = self._dynamic_messages(context, payload, store.images, static_info.get("default_camera"))

        base_scope = f"{static_info.get('backend', 'env')}:{static_info.get('scene', 'default')}:{static_info.get('robot', 'robot')}"
        cache_scope = f"{base_scope}:tool_calling" if self.action_mode == "tool_calling" else base_scope
        wire_schema = None if self.action_mode == "tool_calling" else MAIN_WIRE_SCHEMA
        body = self._body(instructions, messages, mode, wire_schema, cache_scope=cache_scope)
        if self.full_context and self.uses_responses():
            body["include"] = ["reasoning.encrypted_content"]
        pending_commit = None
        if self.full_context:
            wire_messages = list(messages)
            pending_commit = PendingCommit(
                messages=wire_messages,
                sent_state=sent_state,
                sent_skills=skills_snapshot,
                sent_guidance=guidance_count,
                turns=tuple(context["turns"]),
                error_count=len(context.get("errors", ())),
                consumed_images="images" in context,
            )
        return body, pending_commit

    def _receipt(self, batch_id, result, images, *, image_store=None):
        receipt = {"batch_id": batch_id}
        if result is not None:
            receipt["result"] = result
        return self._message("user", compact(receipt), images, image_store=image_store)

    @staticmethod
    def _merge_user_payload(base, *, turn=None, errors=()):
        merged = {}
        if turn is not None:
            merged["batch_id"] = turn.batch.batch_id
            if turn.result is not None:
                merged["result"] = turn.result
        if errors:
            merged["errors"] = list(errors)
        merged.update(base)
        return merged

    def _full_messages(self, context, payload, state, store):
        previous = store.messages
        image_store = store.images
        images = context.get("images", ())
        turns = context["turns"]
        errors = context.get("errors", ())
        if previous:
            messages = list(previous)
            if len(turns) <= 1:
                turn = turns[0] if turns else None
                all_errors = [error for _, error in errors]
                merged_images = (*(turn.images if turn is not None else ()), *images)
                if self.action_mode == "tool_calling" and turn is not None and turn.tool_call is not None:
                    receipt_payload = self._merge_user_payload({}, turn=turn)
                    extra_payload = self._merge_user_payload(state, errors=all_errors)
                    messages.extend(
                        self._tool_result_messages(
                            turn.tool_call,
                            receipt_payload,
                            extra_payload,
                            merged_images,
                            image_store=image_store,
                        )
                    )
                    return messages
                merged = self._merge_user_payload(state, turn=turn, errors=all_errors)
                if merged or merged_images:
                    messages.append(self._message("user", compact(merged), merged_images, image_store=image_store))
                return messages
            for index, turn in enumerate(turns[:-1]):
                turn_errors = [error for at, error in errors if at == index]
                if self.action_mode == "tool_calling" and turn.tool_call is not None:
                    if index > 0:
                        messages.append(self._assistant_tool_call_message(turn.tool_call))
                    receipt_payload = self._merge_user_payload({}, turn=turn)
                    extra_payload = self._merge_user_payload({}, errors=turn_errors)
                    messages.extend(
                        self._tool_result_messages(
                            turn.tool_call,
                            receipt_payload,
                            extra_payload,
                            turn.images,
                            image_store=image_store,
                        )
                    )
                else:
                    messages.append(
                        self._message(
                            "user",
                            compact(self._merge_user_payload({}, turn=turn, errors=turn_errors)),
                            turn.images,
                            image_store=image_store,
                        )
                    )
            last_index = len(turns) - 1
            last_turn = turns[-1]
            tail_errors = [error for at, error in errors if at >= last_index]
            if self.action_mode == "tool_calling" and last_turn.tool_call is not None:
                messages.append(self._assistant_tool_call_message(last_turn.tool_call))
                receipt_payload = self._merge_user_payload({}, turn=last_turn)
                extra_payload = self._merge_user_payload(state, errors=tail_errors)
                messages.extend(
                    self._tool_result_messages(
                        last_turn.tool_call,
                        receipt_payload,
                        extra_payload,
                        (*last_turn.images, *images),
                        image_store=image_store,
                    )
                )
            else:
                merged = self._merge_user_payload(state, turn=last_turn, errors=tail_errors)
                messages.append(
                    self._message("user", compact(merged), (*last_turn.images, *images), image_store=image_store)
                )
            return messages

        if not turns:
            all_errors = [error for _, error in errors]
            merged = self._merge_user_payload(payload, errors=all_errors)
            return [self._message("user", compact(merged), images, image_store=image_store)]

        leading_errors = [error for at, error in errors if at == 0]
        messages = [
            self._message("user", compact(self._merge_user_payload(payload, errors=leading_errors)), images, image_store=image_store)
        ]
        for index, turn in enumerate(turns):
            next_errors = [error for at, error in errors if at == index + 1]
            if self.action_mode == "tool_calling" and turn.tool_call is not None:
                messages.append(self._assistant_tool_call_message(turn.tool_call))
                receipt_payload = self._merge_user_payload({}, turn=turn)
                extra_payload = self._merge_user_payload({}, errors=next_errors)
                messages.extend(
                    self._tool_result_messages(
                        turn.tool_call,
                        receipt_payload,
                        extra_payload,
                        turn.images,
                        image_store=image_store,
                    )
                )
            else:
                messages.append(self._assistant_message(compact({"tools": turn.batch.tools})))
                merged = self._merge_user_payload({}, turn=turn, errors=next_errors)
                messages.append(self._message("user", compact(merged), turn.images, image_store=image_store))
        return messages

    def _dynamic_messages(self, context, payload, image_store=None, default_camera=None):
        turns = context["turns"]
        errors = context.get("errors", ())
        history = list(main_history(turns, default_camera))
        initial_images = context.get("images", ())
        if not initial_images and context.get("initial_images"):
            has_default_show = any(
                call["name"] == "show"
                and call["arguments"].get("camera", default_camera) == default_camera
                and bool(imgs)
                for _bid, calls, _res, imgs in history
                for call in calls
            )
            if not has_default_show:
                initial_images = context["initial_images"]
        if not initial_images and "camera" in payload and not context.get("images"):
            payload = {k: v for k, v in payload.items() if k != "camera"}
        if self.action_mode == "tool_calling":
            leading_errors = [error for _, error in errors] if not turns else [error for at, error in errors if at == 0]
            initial_payload = self._merge_user_payload(payload, errors=leading_errors)
            messages = [
                self._message("user", compact(initial_payload), initial_images, image_store=image_store)
            ]
            last_turn_index = len(turns) - 1
            for index, (turn, (batch_id, calls, result, images)) in enumerate(zip(turns, history)):
                next_errors = [
                    error
                    for at, error in errors
                    if (at >= index + 1 if index == last_turn_index else at == index + 1)
                ]
                if turn.tool_call is not None:
                    messages.append(self._assistant_tool_call_message(turn.tool_call))
                    receipt_payload = {"batch_id": batch_id}
                    if result is not None:
                        receipt_payload["result"] = result
                    extra_payload = {"errors": list(next_errors)} if next_errors else {}
                    messages.extend(
                        self._tool_result_messages(
                            turn.tool_call,
                            receipt_payload,
                            extra_payload,
                            images,
                            image_store=image_store,
                        )
                    )
                    continue
                if calls:
                    messages.append(self._assistant_message(compact({"tools": calls})))
                elif (result or {}).get("status") not in ("error", "warning"):
                    continue
                receipt_payload = {"batch_id": batch_id}
                if result is not None:
                    receipt_payload["result"] = result
                if next_errors:
                    receipt_payload["errors"] = list(next_errors)
                messages.append(self._message("user", compact(receipt_payload), images, image_store=image_store))
            return messages

        messages = [self._message("user", compact(payload), initial_images, image_store=image_store)]
        for index, (batch_id, calls, result, images) in enumerate(history):
            messages.extend(
                self._message("user", error if isinstance(error, str) else compact(error))
                for at, error in errors
                if at == index
            )
            if calls:
                messages.append(self._assistant_message(compact({"tools": calls})))
            elif (result or {}).get("status") not in ("error", "warning"):
                continue
            messages.append(self._receipt(batch_id, result, images, image_store=image_store))
        messages.extend(
            self._message("user", error if isinstance(error, str) else compact(error))
            for at, error in errors
            if at == len(turns)
        )
        return messages

    def _send(self, url, body, deadline, cancel, batch_id, *, replay=None):
        provider = self.provider
        start = time.monotonic()
        last_error = "API 调用失败"
        attempt = transport_failures = 0
        requested_json_again = False
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or cancel.is_set():
                raise GatewayError("API 请求超过总期限或已取消")
            attempt += 1
            retry_after = 0.2 * (transport_failures + 1)
            try:
                timeout = httpx.Timeout(remaining, connect=min(remaining, provider["connect_timeout_s"]))
                client = self._client()
                request = client.build_request(
                    "POST",
                    url,
                    json=body,
                    headers=self._headers(),
                    timeout=timeout,
                )
                with closing(client.send(request, stream=True)) as response:
                    raw = bytearray()
                    for chunk in response.iter_bytes():
                        if cancel.is_set() or time.monotonic() > deadline:
                            raise GatewayError("API 请求超过总期限或已取消")
                        raw.extend(chunk)
                        if len(raw) > 1024 * 1024:
                            raise GatewayError("API 响应超过 1 MiB 上限")
                    if response.status_code >= 300:
                        code = response.status_code
                        last_error = f"API 返回 HTTP {code}"
                        if code not in _RETRYABLE_HTTP_STATUS:
                            hint = "检查 Key、模型名、地址和 response_mode/wire_api 配置"
                            raise GatewayError(f"{last_error}；{hint}。服务信息：{self._error_message(raw)}")
                        retry_after = self._retry_delay(response.headers.get("Retry-After"), retry_after)
                    else:
                        attempt_replay = []
                        try:
                            decoded = strict_json(raw.decode("utf-8"))
                            if not isinstance(decoded, dict):
                                raise ValueError("API 响应必须是对象")
                            value = self._parse(decoded, batch_id, replay=attempt_replay)
                        except (InvalidModelJSON, InvalidModelToolCall) as exc:
                            if requested_json_again:
                                raise GatewayError(f"{exc}，重新生成后仍无效") from exc
                            requested_json_again = True
                            field = self._messages_field()
                            if isinstance(exc, InvalidModelToolCall):
                                retry_text = tool_calling_retry_message(str(exc))
                                if exc.tool_calls:
                                    corrections = self._tool_error_retry_messages(exc.tool_calls, retry_text)
                                else:
                                    corrections = [self._message("user", retry_text)]
                            else:
                                corrections = [self._message("user", json_retry_message())]
                            body = {**body, field: [*body[field], *attempt_replay, *corrections]}
                            continue
                        except (ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError) as exc:
                            reason = str(exc) if isinstance(exc, ProtocolError) else "Invalid API response format or truncated output"
                            raise GatewayError(reason, retry_decision=True) from exc
                        if replay is not None:
                            replay.extend(attempt_replay)
                        raw_usage = decoded.get("usageMetadata") if self.wire_api == "gemini" else decoded.get("usage")
                        request_id = response.headers.get("x-request-id") or response.headers.get("request-id")
                        return ModelReply(
                            value,
                            time.monotonic() - start,
                            attempt,
                            raw_usage or {},
                            request_id,
                            thinking=extract_thinking(decoded, wire_api=self.wire_api),
                        )
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError):
                last_error = "API连接/读取超时或网络连接失败"
            transport_failures += 1
            if transport_failures > provider["max_transport_retries"]:
                break
            remaining = deadline - time.monotonic()
            if retry_after >= remaining or cancel.wait(max(0, retry_after)):
                raise GatewayError("API重试超过总期限或已取消")
        raise GatewayError(last_error + "；已用尽传输重试预算")

    def _error_message(self, raw):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                parsed = parsed[0]
            error = parsed.get("error", {}) if isinstance(parsed, dict) else parsed
            message = error.get("message", "") if isinstance(error, dict) else str(error)
            return redact(str(message), self.secrets)[:300]
        except (ValueError, AttributeError):
            return "非 JSON 错误响应"

    @staticmethod
    def _retry_delay(header, default):
        if not header:
            return default
        try:
            value = float(header)
            if 0 <= value < 3600:
                return value
        except ValueError:
            try:
                return max(0, (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds())
            except (ValueError, TypeError, OverflowError):
                pass
        return default

    def _parse(self, response, batch_id, *, replay=None):
        api = self.wire_api
        native_tools = self.action_mode == "tool_calling"
        raw_calls: list[tuple[str, str, object, str | None, str | None]] = []
        text = ""
        if api == "responses":
            if response.get("status") != "completed":
                incomplete = response.get("incomplete_details")
                reason = incomplete.get("reason") if isinstance(incomplete, dict) else None
                if reason == "max_output_tokens":
                    raise ProtocolError("Responses output was truncated at the output_tokens limit; shorten the single-turn code or split across steps")
                raise ProtocolError(f"Responses output incomplete (status={response.get('status')}, reason={reason})" if reason else "Responses output incomplete")
            output = response["output"]
            if not isinstance(output, list):
                raise ProtocolError("Responses payload missing output list")
            parts = [
                part
                for item in output
                if isinstance(item, dict) and item.get("type") == "message"
                for part in (item.get("content") or ())
            ]
            if any(isinstance(part, dict) and part.get("type") == "refusal" for part in parts):
                raise GatewayError("模型拒绝了请求")
            if replay is not None:
                if native_tools:
                    for item in output:
                        if isinstance(item, dict) and item.get("type") == "function_call":
                            replay.append({**item, "arguments": _safe_wire_arguments(item.get("arguments", "{}"))})
                        else:
                            replay.append(item)
                else:
                    replay.extend(output)
            if native_tools:
                raw_calls = [
                    (item["call_id"], item["name"], item.get("arguments", "{}"), None, None)
                    for item in output
                    if isinstance(item, dict) and item.get("type") == "function_call"
                ]
            else:
                text = "".join(part["text"] for part in parts if part["type"] == "output_text")
        elif api == "anthropic":
            stop_reason = response.get("stop_reason")
            if stop_reason == "refusal":
                details = response.get("stop_details")
                detail_msg = ""
                if isinstance(details, dict):
                    detail_msg = details.get("explanation") or details.get("category") or ""
                raise GatewayError(f"模型拒绝了请求（{detail_msg}）" if detail_msg else "模型拒绝了请求")
            allowed_stops = ("tool_use", "end_turn", "stop_sequence") if native_tools else ("end_turn", "stop_sequence")
            if stop_reason not in allowed_stops:
                raise ProtocolError(f"Anthropic output incomplete (stop_reason={stop_reason})")
            content = response.get("content")
            if not isinstance(content, list) or not content:
                raise ProtocolError("Anthropic response missing content list")
            if replay is not None:
                replay.append({"role": "assistant", "content": list(content)})
            if native_tools:
                raw_calls = [
                    (blk["id"], blk["name"], blk.get("input", {}), None, None)
                    for blk in content
                    if isinstance(blk, dict) and blk.get("type") == "tool_use"
                ]
            else:
                text = "".join(
                    block["text"]
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
                )
        elif api == "gemini":
            candidates = response.get("candidates") or ()
            if not candidates:
                prompt_feedback = response.get("promptFeedback")
                block_reason = prompt_feedback.get("blockReason") if isinstance(prompt_feedback, dict) else None
                if block_reason:
                    raise GatewayError(f"模型拒绝了请求（{block_reason}）")
                raise ProtocolError("Gemini returned no candidate responses")
            if len(candidates) != 1 or not isinstance(candidates[0], dict):
                raise ProtocolError("Gemini must return exactly one candidate response")
            candidate = candidates[0]
            finish_reason = candidate.get("finishReason")
            if finish_reason in _GEMINI_REFUSAL_REASONS:
                raise GatewayError(f"模型拒绝了请求（{finish_reason}）")
            if finish_reason != "STOP":
                raise ProtocolError(f"Gemini output incomplete (finishReason={finish_reason})")
            content = candidate.get("content")
            if not isinstance(content, dict) or not isinstance(content.get("parts"), list) or not content["parts"]:
                raise ProtocolError("Gemini response missing content.parts")
            parts = content["parts"]
            if replay is not None:
                replay.append({"role": content.get("role") or "model", "parts": list(parts)})
            if native_tools:
                for idx, part in enumerate(parts):
                    if isinstance(part, dict) and "functionCall" in part and isinstance(part["functionCall"], dict):
                        fc = part["functionCall"]
                        raw_fc_id = fc.get("id") if isinstance(fc.get("id"), str) and fc.get("id") else None
                        sig = part.get("thoughtSignature") if isinstance(part.get("thoughtSignature"), str) else None
                        raw_calls.append(
                            (
                                raw_fc_id or f"gemini-call-{batch_id}-{idx}",
                                fc["name"],
                                fc.get("args") or {},
                                raw_fc_id,
                                sig,
                            )
                        )
            else:
                text = "".join(
                    part["text"]
                    for part in parts
                    if isinstance(part, dict) and not part.get("thought") and isinstance(part.get("text"), str)
                )
        else:
            choices = response["choices"]
            allowed_finish = ("tool_calls", "stop") if native_tools else ("stop",)
            finish_reason = choices[0].get("finish_reason") if len(choices) == 1 and isinstance(choices[0], dict) else None
            if len(choices) != 1 or finish_reason not in allowed_finish:
                if finish_reason == "length":
                    raise ProtocolError("Model output was truncated at the output_tokens limit (finish_reason=length); shorten the single-turn code or split across steps")
                raise ProtocolError(f"Model must return one complete response (finish_reason={finish_reason})" if finish_reason else "Model must return one complete response")
            message = choices[0]["message"]
            if message.get("refusal"):
                raise GatewayError("模型拒绝了请求")
            if replay is not None:
                if native_tools:
                    tool_calls = message.get("tool_calls")
                    assistant = {
                        "role": "assistant",
                        "content": message.get("content") if tool_calls else (message.get("content") or ""),
                    }
                    if tool_calls:
                        sanitized_calls = []
                        for tc in tool_calls:
                            if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                                fn = dict(tc["function"])
                                if "arguments" in fn:
                                    fn["arguments"] = _safe_wire_arguments(fn["arguments"])
                                sanitized_calls.append({**tc, "function": fn})
                            else:
                                sanitized_calls.append(tc)
                        assistant["tool_calls"] = sanitized_calls
                else:
                    assistant = {"role": "assistant", "content": message.get("content") or ""}
                for field in ("reasoning_content", "reasoning", "reasoning_details", "thinking"):
                    if field in message:
                        assistant[field] = message[field]
                replay.append(assistant)
            if native_tools:
                raw_calls = [
                    (tc["id"], tc["function"]["name"], tc["function"].get("arguments", "{}"), None, None)
                    for tc in (message.get("tool_calls") or ())
                ]
            else:
                text = message.get("content")
                if isinstance(text, list):
                    text = "".join(part["text"] for part in text if part["type"] == "text")
        if native_tools:
            if not raw_calls:
                raise InvalidModelToolCall("Must call either run_python or finish", tool_calls=())
            if len(raw_calls) > 1:
                raise InvalidModelToolCall(
                    "Only one native tool call is allowed per turn",
                    tool_calls=tuple((str(cid), str(name)) for cid, name, _, _, _ in raw_calls),
                )
            cid, name, raw_args, raw_id, thought_sig = raw_calls[0]
            return validate_native_tool_call(
                cid,
                name,
                raw_args,
                raw_id=raw_id,
                thought_signature=thought_sig,
            )
        value = decode(text)
        if isinstance(value, dict):
            for field, schema in MAIN_OUTPUTS.items():
                if field not in value:
                    continue
                validate(value, schema)
                if field == "tools":
                    return Decision(batch=ToolBatch(batch_id, value["tools"]))
                return Decision(finish=value)
        raise ProtocolError(f"Reply must contain one of: {', '.join(MAIN_OUTPUTS)}")
