"""Comprehensive protocol, loop, retry, and integration tests for `action_mode="tool_calling"`."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from bridge.protocol import ToolBatch, ToolResult
from harness.config import DEFAULTS, PROVIDER_DEFAULTS, load_config
from harness.context import ContextStore
from harness.demo_policy import DemoGateway
from harness.episode import Harness
from harness.events import EventLog
from harness.gateway import GatewayError, ModelGateway
from harness.loop import AgentLoop, task_context
from harness.prompt import build_system_prompt
from harness.protocol import (
    InvalidModelToolCall,
    NativeToolCall,
    Turn,
    validate_native_tool_call,
)
from harness.session import run_session
from harness.tools import HarnessToolSuite, build_tool_specs
from tests.test_code_runner import FakeCodeBridge


FAKE_JPEG_1 = b"\xff\xd8\xff\xe0IMG1\xff\xd9"
FAKE_JPEG_2 = b"\xff\xd8\xff\xe0IMG2\xff\xd9"

SAMPLE_STATIC = {
    "backend": "fake",
    "robot": "dual_fake",
    "scene": "bench",
    "coordinate_frame": {"name": "world", "units": "m", "description": "右手世界坐标系"},
    "arms": {
        "left": {
            "dofs": 6,
            "opening_range_m": [0.0, 0.08],
            "workspace_min_m": [-0.5, 0.0, 0.75],
            "workspace_max_m": [0.5, 0.7, 1.25],
            "approach_axis_tcp": [0.0, 0.0, 1.0],
            "closing_axis_tcp": [0.0, 1.0, 0.0],
        },
        "right": {
            "dofs": 6,
            "opening_range_m": [0.0, 0.08],
            "workspace_min_m": [-0.5, 0.0, 0.75],
            "workspace_max_m": [0.5, 0.7, 1.25],
            "approach_axis_tcp": [0.0, 0.0, 1.0],
            "closing_axis_tcp": [0.0, 1.0, 0.0],
        },
    },
    "cameras": {"cam_head": {"role": "main"}, "left_wrist": {"role": "wrist"}},
    "default_camera": "cam_head",
    "capabilities": {"get_info": True, "locate": True, "measure": True},
}


def _provider(wire_api: str = "chat_completions", **overrides) -> dict:
    base_urls = {
        "chat_completions": "https://api.example.com/v1",
        "responses": "https://api.example.com/v1",
        "anthropic": "https://api.anthropic.com",
        "gemini": "https://generativelanguage.googleapis.com",
    }
    models = {
        "chat_completions": "gpt-test",
        "responses": "gpt-test-resp",
        "anthropic": "claude-opus-5-5",
        "gemini": "gemini-2.5-pro",
    }
    return {
        **PROVIDER_DEFAULTS,
        "base_url": base_urls[wire_api],
        "api_key": "sk-test-tool-calling",
        "model": models[wire_api],
        "wire_api": wire_api,
        "response_mode": "json_schema",
        **overrides,
    }


def _tool_specs():
    return build_tool_specs(SAMPLE_STATIC, supports_get_info=True, supports_wait=True)


def _poll_reply(pending):
    while (reply := pending.poll()) is None:
        pass
    return reply


def _make_tool_call_response(wire_api: str, calls: list[tuple[str, str, dict | str]], *, thinking: str = "") -> dict:
    """Build a provider wire response containing the given list of (call_id, name, args) tool calls."""
    if wire_api == "chat_completions":
        msg: dict = {
            "role": "assistant",
            "content": None if calls else "我将先观察桌面",
        }
        if calls:
            msg["tool_calls"] = [
                {
                    "id": cid,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                    },
                }
                for cid, name, args in calls
            ]
        if thinking:
            msg["reasoning_content"] = thinking
        return {
            "choices": [{"finish_reason": "tool_calls" if calls else "stop", "message": msg}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }
    if wire_api == "responses":
        output: list[dict] = []
        if thinking:
            output.append(
                {
                    "id": "rs_1",
                    "type": "reasoning",
                    "encrypted_content": "ENC_PAYLOAD_1",
                    "summary": [{"type": "summary_text", "text": thinking}],
                }
            )
        if calls:
            for idx, (cid, name, args) in enumerate(calls):
                output.append(
                    {
                        "id": f"fc_{idx}",
                        "type": "function_call",
                        "call_id": cid,
                        "name": name,
                        "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                    }
                )
        else:
            output.append(
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "我将先观察桌面"}],
                }
            )
        return {"status": "completed", "output": output, "usage": {"input_tokens": 100, "output_tokens": 20}}
    if wire_api == "anthropic":
        content: list[dict] = []
        if thinking:
            content.append({"type": "thinking", "thinking": thinking, "signature": "sig-ant-1"})
            content.append({"type": "redacted_thinking", "data": "REDACTED_BLOB"})
        if calls:
            for cid, name, args in calls:
                content.append(
                    {
                        "type": "tool_use",
                        "id": cid,
                        "name": name,
                        "input": args if isinstance(args, dict) else {"code": args},
                    }
                )
            stop_reason = "tool_use"
        else:
            content.append({"type": "text", "text": "我将先观察桌面"})
            stop_reason = "end_turn"
        return {
            "id": "msg_ant",
            "type": "message",
            "role": "assistant",
            "stop_reason": stop_reason,
            "content": content,
            "usage": {"input_tokens": 100, "output_tokens": 20},
        }
    if wire_api == "gemini":
        parts: list[dict] = []
        if thinking:
            parts.append({"text": thinking, "thought": True})
        if calls:
            for idx, (_cid, name, args) in enumerate(calls):
                part: dict = {
                    "functionCall": {
                        "name": name,
                        "args": args if isinstance(args, dict) else {"code": args},
                    }
                }
                if idx == 0 and thinking:
                    part["thoughtSignature"] = "gem-sig-fc-1"
                parts.append(part)
        else:
            parts.append({"text": "我将先观察桌面"})
        return {
            "candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": parts}}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20, "totalTokenCount": 120},
        }
    raise ValueError(wire_api)


def _assert_no_consecutive_same_role(messages: list[dict], *, role: str) -> None:
    prev_role = None
    for item in messages:
        cur_role = item.get("role")
        if cur_role == role and prev_role == role:
            raise AssertionError(f"Found consecutive role={role!r} messages: {messages}")
        prev_role = cur_role


def _recursive_keys(obj) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(k)
            keys.update(_recursive_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_recursive_keys(item))
    return keys


class WarningBridge(FakeCodeBridge):
    """FakeCodeBridge with configurable async warnings and mutable state."""

    def __init__(self):
        super().__init__()
        self.async_warnings: list[dict] = []
        self.left_pos = [-0.2, 0.3, 0.9]
        self.left_contact = "no_contact"

    def get_info(self, scope="all", *, call_id=None, batch_id=None, step=None, task_id=None):
        res = super().get_info(scope, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
        if "state" in res.payload:
            res.payload["state"]["arms"]["left"]["tcp"]["position_m"] = list(self.left_pos)
            res.payload["state"]["arms"]["left"]["contact"] = self.left_contact
        return res

    def poll_warnings(self):
        out = list(self.async_warnings)
        self.async_warnings.clear()
        return out


class ToolCallingConfigAndProtocolTests(unittest.TestCase):
    def test_config_and_session_validate_tool_calling_action_mode(self):
        self.assertEqual(DEFAULTS["runtime"]["action_mode"], "tool_calling")
        gw_default = ModelGateway(_provider())
        self.assertEqual(gw_default.action_mode, "tool_calling")
        gw_default.close()
        self.assertEqual(DemoGateway().action_mode, "tool_calling")
        self.assertIn("run_python(code=...)", build_system_prompt(SAMPLE_STATIC, _tool_specs(), full_context=True))

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_text(json.dumps({"provider": {"model": "m"}}), encoding="utf-8")
            self.assertEqual(load_config(cfg)["runtime"]["action_mode"], "tool_calling")

            cfg.write_text(
                json.dumps({"provider": {"model": "m"}, "runtime": {"action_mode": "tool_calling"}}),
                encoding="utf-8",
            )
            loaded = load_config(cfg)
            self.assertEqual(loaded["runtime"]["action_mode"], "tool_calling")

            for bad_mode in ("code", "code_tools", "invalid_mode"):
                cfg.write_text(
                    json.dumps({"provider": {"model": "m"}, "runtime": {"action_mode": bad_mode}}),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "tool_calling"):
                    load_config(cfg)

        for bad_mode in ("code", "code_tools", "invalid_mode"):
            with self.assertRaisesRegex(ValueError, "action_mode"):
                ModelGateway(_provider(), action_mode=bad_mode)
            with self.assertRaisesRegex(ValueError, "action_mode"):
                DemoGateway(action_mode=bad_mode)
            with self.assertRaisesRegex(ValueError, "action_mode"):
                run_session(DEFAULTS, bridge=FakeCodeBridge(), demo=True, once=True, action_mode=bad_mode)

    def test_system_prompt_tool_calling_contract_and_prefix_stability(self):
        specs = build_tool_specs(
            SAMPLE_STATIC,
            supports_get_info=True,
            supports_wait=False,
            enabled_tools={"get_info": True, "measure": False, "wait": False, "update_plan": False, "edit_skill": False},
        )
        p1 = build_system_prompt(SAMPLE_STATIC, specs, full_context=True, action_mode="tool_calling")
        p2 = build_system_prompt(SAMPLE_STATIC, specs, full_context=True, action_mode="tool_calling")
        self.assertEqual(p1, p2)
        self.assertIn("run_python(code=...)", p1)
        self.assertIn("finish(status=", p1)
        self.assertIn("without Markdown code fences", p1)
        self.assertIn("robo.parallel", p1)
        self.assertIn("align_tcp_rot", p1)
        self.assertIn("moved_arms", p1)
        self.assertIn("stdout", p1)
        self.assertIn("do NOT use `print(...)` to echo raw `robo.*` receipts", p1)
        self.assertIn("`robo.locate`", p1)
        self.assertNotIn("robo.measure", p1)
        self.assertIn("without spending an extra model round-trip", p1)
        self.assertNotIn('{"tools":[', p1)
        self.assertNotIn("robo.update_plan(", p1)

    def test_validate_native_tool_call_valid_and_invalid_cases(self):
        d1 = validate_native_tool_call("c1", "run_python", '{"code": "x = 1\\nrobo.show()"}')
        self.assertEqual(d1.code, "x = 1\nrobo.show()")
        self.assertEqual(d1.tool_call, NativeToolCall("c1", "run_python", {"code": "x = 1\nrobo.show()"}))

        d_ok = validate_native_tool_call("c2", "finish", '{"status": "completed"}')
        self.assertEqual(d_ok.finish, {"status": "completed"})

        # Optional empty/null message on completed is normalized cleanly
        d_ok_empty = validate_native_tool_call("c3", "finish", {"status": "completed", "message": ""})
        self.assertEqual(d_ok_empty.finish, {"status": "completed"})
        d_ok_null = validate_native_tool_call("c4", "finish", {"status": "completed", "message": None})
        self.assertEqual(d_ok_null.finish, {"status": "completed"})

        d_fail = validate_native_tool_call("c5", "finish", {"status": "failed", "message": "IK 无解"})
        self.assertEqual(d_fail.finish, {"status": "failed", "message": "IK 无解"})

        bad_cases = [
            ("e1", "run_python", "{bad json"),
            ("e2", "run_python", '{"code": "x=1", "code": "x=2"}'),
            ("e3", "run_python", '["not", "dict"]'),
            ("e4", "run_python", {"code": ""}),
            ("e5", "run_python", {"code": "   \n# comment only\n"}),
            ("e6", "run_python", {"code": "def broken(:"}),
            ("e7", "run_python", {"code": "```python\nrobo.show()\n```"}),
            ("e8", "run_python", {"code": "x = 1", "extra": True}),
            ("e9", "run_python", {"code": "x = 1\n" * 6000}),
            ("e10", "finish", {"status": "failed"}),
            ("e11", "finish", {"status": "failed", "message": ""}),
            ("e12", "finish", {"status": "unknown"}),
            ("e13", "finish", {"status": "completed", "message": 123}),
            ("e14", "move", {"position_m": [0.0, 0.3, 0.9]}),
        ]
        for cid, name, raw_args in bad_cases:
            with self.subTest(cid=cid, name=name):
                with self.assertRaises(InvalidModelToolCall) as raised:
                    validate_native_tool_call(cid, name, raw_args)
                self.assertEqual(raised.exception.tool_calls, ((cid, name),))


class ToolCallingWireProtocolTests(unittest.TestCase):
    def test_chat_completions_full_and_dynamic_modes_and_multi_turn_recovery(self):
        sent_bodies: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent_bodies.append(json.loads(request.content.decode("utf-8")))
            if len(sent_bodies) == 1:
                return httpx.Response(
                    200,
                    json=_make_tool_call_response(
                        "chat_completions",
                        [("call_1", "run_python", {"code": "robo.show()"})],
                        thinking="先观测桌面",
                    ),
                )
            return httpx.Response(
                200,
                json=_make_tool_call_response("chat_completions", [("call_2", "finish", {"status": "completed"})]),
            )

        gw = ModelGateway(
            _provider("chat_completions", prompt_cache_key="auto", response_mode="json_schema"),
            context_mode="full",
            action_mode="tool_calling",
        )
        client = httpx.Client(transport=httpx.MockTransport(handler))
        specs = _tool_specs()
        try:
            with patch.object(gw, "_client", return_value=client):
                ctx = task_context(SAMPLE_STATIC, "t1", "观察并完成")
                ctx["images"] = (FAKE_JPEG_1,)
                ctx["skills"] = {"tip-a": "v1"}
                ctx["remaining_decisions"] = 10

                p1 = gw.decide(ctx, specs)
                r1 = _poll_reply(p1)
                gw.release()
                self.assertEqual(r1.value.code, "robo.show()")
                self.assertEqual(r1.value.tool_call.id, "call_1")
                self.assertEqual(r1.thinking, "先观测桌面")

                ctx["turns"].append(
                    Turn(
                        ToolBatch(1, [{"steps": 0, "name": "show", "arguments": {}}]),
                        {"status": "ok", "feedback": [{"call_id": 1, "step": 0, "name": "show", "status": "ok"}]},
                        (FAKE_JPEG_2,),
                        (1,),
                        code="robo.show()",
                        tool_call=r1.value.tool_call,
                    )
                )
                ctx["skills"]["tip-b"] = "v2"
                ctx["remaining_decisions"] = 9
                p2 = gw.decide(ctx, specs)
                r2 = _poll_reply(p2)
                gw.release()
                self.assertEqual(r2.value.finish, {"status": "completed"})

            b1, b2 = sent_bodies
            # Round 1 request contract
            self.assertNotIn("response_format", b1)
            self.assertEqual(b1["tool_choice"], "required")
            self.assertIs(b1["parallel_tool_calls"], False)
            self.assertEqual([t["function"]["name"] for t in b1["tools"]], ["run_python", "finish"])
            self.assertEqual(b1["prompt_cache_key"], "main:fake:bench:dual_fake:tool_calling")

            # Round 2 replay + strict text-only role="tool" + separate user message for images & extra_payload
            self.assertEqual(b2["messages"][0]["content"], b1["messages"][0]["content"])
            replayed_asst = b2["messages"][2]
            self.assertEqual(replayed_asst["role"], "assistant")
            self.assertIsNone(replayed_asst["content"])
            self.assertEqual(replayed_asst["reasoning_content"], "先观测桌面")
            self.assertEqual(replayed_asst["tool_calls"][0]["id"], "call_1")

            tool_msg = b2["messages"][3]
            self.assertEqual(tool_msg["role"], "tool")
            self.assertEqual(tool_msg["tool_call_id"], "call_1")
            self.assertIsInstance(tool_msg["content"], str)
            self.assertNotIn("image_url", tool_msg["content"])
            receipt = json.loads(tool_msg["content"])
            self.assertEqual(receipt["batch_id"], 1)
            self.assertEqual(receipt["result"]["status"], "ok")

            user_msg = b2["messages"][4]
            self.assertEqual(user_msg["role"], "user")
            self.assertEqual(user_msg["content"][0]["type"], "text")
            extra = json.loads(user_msg["content"][0]["text"])
            self.assertEqual(extra["remaining_decisions"], 9)
            self.assertEqual(extra["skills_patch"], {"upsert": {"tip-b": "v2"}})
            self.assertEqual(user_msg["content"][1]["type"], "image_url")
            self.assertTrue(user_msg["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

            # Full mode with previous non-empty and >1 uncommitted turns pairs every tool_call_id
            multi_ctx = task_context(SAMPLE_STATIC, "t-multi", "多轮补齐")
            multi_ctx["context_store"].messages = [
                gw._message("user", '{"task":"多轮补齐"}'),
                gw._assistant_tool_call_message(NativeToolCall("c1", "run_python", {"code": "x=1"})),
            ]
            multi_ctx["turns"] = [
                Turn(
                    ToolBatch(1, []),
                    {"status": "ok", "feedback": []},
                    (),
                    (),
                    code="x=1",
                    tool_call=NativeToolCall("c1", "run_python", {"code": "x=1"}),
                ),
                Turn(
                    ToolBatch(2, []),
                    {"status": "ok", "feedback": []},
                    (FAKE_JPEG_1,),
                    (),
                    code="robo.show()",
                    tool_call=NativeToolCall("c2", "run_python", {"code": "robo.show()"}),
                ),
            ]
            multi_body = gw.build_main(multi_ctx, specs)
            roles = [m["role"] for m in multi_body["messages"]]
            self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant", "tool", "user"])
            self.assertEqual(multi_body["messages"][4]["tool_calls"][0]["id"], "c2")
            self.assertEqual(multi_body["messages"][5]["tool_call_id"], "c2")
        finally:
            client.close()
            gw.close()

        # Dynamic mode: deduplicates older show images while keeping every tool_call paired
        gw_dyn = ModelGateway(_provider("chat_completions"), context_mode="dynamic", action_mode="tool_calling")
        try:
            dyn_ctx = task_context(SAMPLE_STATIC, "t-dyn", "连续观测")
            dyn_ctx["turns"] = [
                Turn(
                    ToolBatch(1, [{"steps": 0, "name": "show", "arguments": {}}]),
                    {"status": "ok", "feedback": [{"call_id": 1, "step": 0, "name": "show", "status": "ok"}]},
                    (FAKE_JPEG_1,),
                    (1,),
                    code="robo.show()",
                    tool_call=NativeToolCall("d1", "run_python", {"code": "robo.show()"}),
                ),
                Turn(
                    ToolBatch(2, [{"steps": 0, "name": "show", "arguments": {}}]),
                    {"status": "ok", "feedback": [{"call_id": 2, "step": 0, "name": "show", "status": "ok"}]},
                    (FAKE_JPEG_2,),
                    (2,),
                    code="robo.show()",
                    tool_call=NativeToolCall("d2", "run_python", {"code": "robo.show()"}),
                ),
            ]
            dyn_body = gw_dyn.build_main(dyn_ctx, specs)
            # Turn 1 had image deduplicated -> no user message after d1 tool result; Turn 2 keeps image
            self.assertEqual(
                [m["role"] for m in dyn_body["messages"]],
                ["system", "user", "assistant", "tool", "assistant", "tool", "user"],
            )
            self.assertEqual(dyn_body["messages"][2]["tool_calls"][0]["id"], "d1")
            self.assertEqual(dyn_body["messages"][3]["tool_call_id"], "d1")
            self.assertEqual(dyn_body["messages"][4]["tool_calls"][0]["id"], "d2")
            self.assertEqual(dyn_body["messages"][5]["tool_call_id"], "d2")
            self.assertEqual(dyn_body["messages"][6]["content"][1]["type"], "image_url")
        finally:
            gw_dyn.close()

    def test_responses_tool_calling_full_and_dynamic_modes(self):
        sent_bodies: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent_bodies.append(json.loads(request.content.decode("utf-8")))
            if len(sent_bodies) == 1:
                return httpx.Response(
                    200,
                    json=_make_tool_call_response(
                        "responses",
                        [("resp_call_1", "run_python", {"code": "robo.show()"})],
                        thinking="响应思考摘要",
                    ),
                )
            return httpx.Response(
                200,
                json=_make_tool_call_response("responses", [("resp_call_2", "finish", {"status": "completed"})]),
            )

        gw = ModelGateway(
            _provider("responses", reasoning_effort="medium", response_mode="json_schema"),
            context_mode="full",
            action_mode="tool_calling",
        )
        client = httpx.Client(transport=httpx.MockTransport(handler))
        specs = _tool_specs()
        try:
            with patch.object(gw, "_client", return_value=client):
                ctx = task_context(SAMPLE_STATIC, "t-resp", "观察桌面")
                ctx["images"] = (FAKE_JPEG_1,)
                ctx["remaining_decisions"] = 8
                p1 = gw.decide(ctx, specs)
                r1 = _poll_reply(p1)
                gw.release()
                self.assertEqual(r1.thinking, "响应思考摘要")
                self.assertEqual(r1.value.tool_call.id, "resp_call_1")

                ctx["turns"].append(
                    Turn(
                        ToolBatch(1, [{"steps": 0, "name": "show", "arguments": {}}]),
                        {"status": "ok", "feedback": [{"call_id": 1, "step": 0, "name": "show", "status": "ok"}]},
                        (FAKE_JPEG_2,),
                        (1,),
                        code="robo.show()",
                        tool_call=r1.value.tool_call,
                    )
                )
                ctx["remaining_decisions"] = 7
                p2 = gw.decide(ctx, specs)
                r2 = _poll_reply(p2)
                gw.release()
                self.assertEqual(r2.value.finish, {"status": "completed"})

            b1, b2 = sent_bodies
            # Round 1 request contract
            self.assertNotIn("text", b1)
            self.assertEqual(b1["tool_choice"], "required")
            self.assertIs(b1["parallel_tool_calls"], False)
            self.assertEqual(b1["include"], ["reasoning.encrypted_content"])
            self.assertEqual(
                [(t["type"], t["name"], t["strict"]) for t in b1["tools"]],
                [("function", "run_python", False), ("function", "finish", False)],
            )
            self.assertIn("parameters", b1["tools"][0])

            # Round 2 replays full output items (encrypted reasoning + function_call), then function_call_output + user
            inp = b2["input"]
            self.assertEqual(inp[1]["type"], "reasoning")
            self.assertEqual(inp[1]["encrypted_content"], "ENC_PAYLOAD_1")
            self.assertEqual(inp[2]["type"], "function_call")
            self.assertEqual(inp[2]["call_id"], "resp_call_1")
            self.assertEqual(inp[3]["type"], "function_call_output")
            self.assertEqual(inp[3]["call_id"], "resp_call_1")
            self.assertIsInstance(inp[3]["output"], str)
            self.assertEqual(inp[4]["role"], "user")
            self.assertEqual(inp[4]["content"][0]["type"], "input_text")
            self.assertEqual(inp[4]["content"][1]["type"], "input_image")

            # Full mode with >1 uncommitted turns inserts function_call item before turn 2 output
            multi_ctx = task_context(SAMPLE_STATIC, "t-rmulti", "多轮")
            multi_ctx["context_store"].messages = [
                gw._message("user", '{"task":"多轮"}'),
                gw._assistant_tool_call_message(NativeToolCall("rc1", "run_python", {"code": "x=1"})),
            ]
            multi_ctx["turns"] = [
                Turn(ToolBatch(1, []), {"status": "ok"}, (), (), code="x=1", tool_call=NativeToolCall("rc1", "run_python", {"code": "x=1"})),
                Turn(ToolBatch(2, []), {"status": "ok"}, (), (), code="y=2", tool_call=NativeToolCall("rc2", "run_python", {"code": "y=2"})),
            ]
            mb = gw.build_main(multi_ctx, specs)
            self.assertEqual(
                [item.get("type") or item.get("role") for item in mb["input"]],
                ["user", "function_call", "function_call_output", "function_call", "function_call_output"],
            )
            self.assertEqual(mb["input"][3]["call_id"], "rc2")
            self.assertEqual(mb["input"][4]["call_id"], "rc2")
        finally:
            client.close()
            gw.close()

        # Dynamic mode reconstruction uses {"type": "function_call", ...}, NOT {"role": "assistant", ...}
        gw_dyn = ModelGateway(_provider("responses"), context_mode="dynamic", action_mode="tool_calling")
        try:
            dyn_ctx = task_context(SAMPLE_STATIC, "t-rdyn", "动态模式")
            dyn_ctx["turns"] = [
                Turn(
                    ToolBatch(1, [{"steps": 0, "name": "show", "arguments": {}}]),
                    {"status": "ok", "feedback": [{"call_id": 1, "step": 0, "name": "show", "status": "ok"}]},
                    (FAKE_JPEG_1,),
                    (1,),
                    code="robo.show()",
                    tool_call=NativeToolCall("rd1", "run_python", {"code": "robo.show()"}),
                )
            ]
            dyn_body = gw_dyn.build_main(dyn_ctx, specs)
            self.assertNotIn("include", dyn_body)
            fc = dyn_body["input"][1]
            self.assertEqual(fc["type"], "function_call")
            self.assertNotIn("role", fc)
            self.assertEqual(fc["call_id"], "rd1")
            self.assertEqual(fc["name"], "run_python")
            self.assertEqual(json.loads(fc["arguments"]), {"code": "robo.show()"})
            self.assertEqual(dyn_body["input"][2]["type"], "function_call_output")
            self.assertEqual(dyn_body["input"][2]["call_id"], "rd1")
            self.assertEqual(dyn_body["input"][3]["role"], "user")
            self.assertEqual(dyn_body["input"][3]["content"][1]["type"], "input_image")
        finally:
            gw_dyn.close()

    def test_anthropic_tool_calling_thinking_conflict_caching_and_alternation(self):
        sent_bodies: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent_bodies.append(json.loads(request.content.decode("utf-8")))
            if len(sent_bodies) == 1:
                return httpx.Response(
                    200,
                    json=_make_tool_call_response(
                        "anthropic",
                        [("toolu_1", "run_python", {"code": "robo.show()"})],
                        thinking="先查看夹爪位置",
                    ),
                )
            return httpx.Response(
                200,
                json=_make_tool_call_response("anthropic", [("toolu_2", "finish", {"status": "completed"})]),
            )

        # 1. With reasoning_effort set -> thinking enabled -> tool_choice MUST be type="auto" (not "any")
        gw_think = ModelGateway(
            _provider("anthropic", reasoning_effort="high", response_mode="json_schema"),
            context_mode="full",
            action_mode="tool_calling",
        )
        client = httpx.Client(transport=httpx.MockTransport(handler))
        specs = _tool_specs()
        try:
            with patch.object(gw_think, "_client", return_value=client):
                ctx = task_context(SAMPLE_STATIC, "t-ant", "检查桌面")
                ctx["images"] = (FAKE_JPEG_1,)
                ctx["remaining_decisions"] = 12
                p1 = gw_think.decide(ctx, specs)
                r1 = _poll_reply(p1)
                gw_think.release()
                self.assertEqual(r1.thinking, "先查看夹爪位置")

                ctx["turns"].append(
                    Turn(
                        ToolBatch(1, [{"steps": 0, "name": "show", "arguments": {}}]),
                        {"status": "ok", "feedback": [{"call_id": 1, "step": 0, "name": "show", "status": "ok"}]},
                        (FAKE_JPEG_2,),
                        (1,),
                        code="robo.show()",
                        tool_call=r1.value.tool_call,
                    )
                )
                ctx["remaining_decisions"] = 11
                p2 = gw_think.decide(ctx, specs)
                r2 = _poll_reply(p2)
                gw_think.release()
                self.assertEqual(r2.value.finish, {"status": "completed"})

            b1, b2 = sent_bodies
            self.assertIn("thinking", b1)
            self.assertEqual(b1["tool_choice"], {"type": "auto", "disable_parallel_tool_use": True})
            self.assertNotIn("format", b1.get("output_config", {}))
            self.assertEqual([t["name"] for t in b1["tools"]], ["run_python", "finish"])
            self.assertIn("input_schema", b1["tools"][0])

            # Round 2: strict user <-> assistant alternation, merged single user msg, valid cache_control
            self.assertEqual([m["role"] for m in b2["messages"]], ["user", "assistant", "user"])
            self.assertNotIn("cache_control", b2["messages"][0]["content"][-1])
            self.assertEqual(b2["messages"][1]["content"][0]["signature"], "sig-ant-1")
            self.assertEqual(b2["messages"][1]["content"][1]["type"], "redacted_thinking")
            self.assertEqual(b2["messages"][1]["content"][2]["type"], "tool_use")
            user2_blocks = b2["messages"][2]["content"]
            self.assertEqual(user2_blocks[0]["type"], "tool_result")
            self.assertEqual(user2_blocks[0]["tool_use_id"], "toolu_1")
            self.assertEqual(user2_blocks[0]["content"][0]["type"], "text")
            self.assertEqual(user2_blocks[0]["content"][1]["type"], "image")
            self.assertEqual(user2_blocks[1]["type"], "text")
            self.assertEqual(user2_blocks[-1]["cache_control"], {"type": "ephemeral"})

            # Empty extra_payload puts cache_control directly on tool_result block
            ctx_no_extra = task_context(SAMPLE_STATIC, "t-ant-no-extra", "检查")
            ctx_no_extra["context_store"].messages = [
                gw_think._message("user", '{"task":"检查"}'),
                gw_think._assistant_tool_call_message(NativeToolCall("toolu_x", "run_python", {"code": "robo.show()"})),
            ]
            ctx_no_extra["turns"] = [
                Turn(
                    ToolBatch(1, []),
                    {"status": "ok"},
                    (FAKE_JPEG_1,),
                    (),
                    code="robo.show()",
                    tool_call=NativeToolCall("toolu_x", "run_python", {"code": "robo.show()"}),
                )
            ]
            b_no_extra = gw_think.build_main(ctx_no_extra, specs)
            self.assertEqual(len(b_no_extra["messages"][-1]["content"]), 1)
            self.assertEqual(b_no_extra["messages"][-1]["content"][0]["type"], "tool_result")
            self.assertEqual(b_no_extra["messages"][-1]["content"][0]["cache_control"], {"type": "ephemeral"})

            # Full mode with >1 uncommitted turns keeps strict alternation
            ctx_multi = task_context(SAMPLE_STATIC, "t-ant-multi", "多轮")
            ctx_multi["context_store"].messages = [
                gw_think._message("user", '{"task":"多轮"}'),
                gw_think._assistant_tool_call_message(NativeToolCall("ta1", "run_python", {"code": "x=1"})),
            ]
            ctx_multi["turns"] = [
                Turn(ToolBatch(1, []), {"status": "ok"}, (), (), code="x=1", tool_call=NativeToolCall("ta1", "run_python", {"code": "x=1"})),
                Turn(ToolBatch(2, []), {"status": "ok"}, (), (), code="y=2", tool_call=NativeToolCall("ta2", "run_python", {"code": "y=2"})),
            ]
            b_multi = gw_think.build_main(ctx_multi, specs)
            self.assertEqual([m["role"] for m in b_multi["messages"]], ["user", "assistant", "user", "assistant", "user"])
            self.assertEqual(b_multi["messages"][3]["content"][0]["id"], "ta2")
            self.assertEqual(b_multi["messages"][4]["content"][0]["tool_use_id"], "ta2")

            # Empty content list raises ProtocolError (never replayed as invalid empty assistant message)
            with self.assertRaises(ValueError):
                gw_think._parse({"stop_reason": "end_turn", "content": []}, 9)
        finally:
            client.close()
            gw_think.close()

        # 2. Without reasoning_effort -> tool_choice MUST be type="any"
        gw_no_think = ModelGateway(
            _provider("anthropic", reasoning_effort=None),
            context_mode="full",
            action_mode="tool_calling",
        )
        try:
            body_nt = gw_no_think.build_main(task_context(SAMPLE_STATIC, "t-nt", "测试"), specs)
            self.assertNotIn("thinking", body_nt)
            self.assertEqual(body_nt["tool_choice"], {"type": "any", "disable_parallel_tool_use": True})
        finally:
            gw_no_think.close()

        # 3. Dynamic mode with out-of-range error index never creates consecutive user messages
        gw_dyn = ModelGateway(_provider("anthropic"), context_mode="dynamic", action_mode="tool_calling")
        try:
            dyn_empty = task_context(SAMPLE_STATIC, "t-de", "空轮报错")
            dyn_empty["errors"] = [(2, "late_error")]
            body_de = gw_dyn.build_main(dyn_empty, specs)
            _assert_no_consecutive_same_role(body_de["messages"], role="user")
            self.assertIn("late_error", body_de["messages"][0]["content"][0]["text"])

            dyn_one = task_context(SAMPLE_STATIC, "t-d1", "单轮报错")
            dyn_one["turns"] = [
                Turn(ToolBatch(1, []), {"status": "ok"}, (), (), code="x=1", tool_call=NativeToolCall("td1", "run_python", {"code": "x=1"}))
            ]
            dyn_one["errors"] = [(5, "tail_error")]
            body_d1 = gw_dyn.build_main(dyn_one, specs)
            _assert_no_consecutive_same_role(body_d1["messages"], role="user")
            self.assertEqual([m["role"] for m in body_d1["messages"]], ["user", "assistant", "user"])
            self.assertIn("tail_error", body_d1["messages"][-1]["content"][-1]["text"])
        finally:
            gw_dyn.close()

    def test_gemini_tool_calling_schema_thought_replay_and_function_response(self):
        sent_bodies: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent_bodies.append(json.loads(request.content.decode("utf-8")))
            if len(sent_bodies) == 1:
                return httpx.Response(
                    200,
                    json=_make_tool_call_response(
                        "gemini",
                        [("gem_1", "run_python", {"code": "robo.show()"})],
                        thinking="先用相机看清桌面",
                    ),
                )
            return httpx.Response(
                200,
                json=_make_tool_call_response("gemini", [("gem_2", "finish", {"status": "completed"})]),
            )

        gw = ModelGateway(
            _provider("gemini", reasoning_effort="high", response_mode="json_schema"),
            context_mode="full",
            action_mode="tool_calling",
        )
        client = httpx.Client(transport=httpx.MockTransport(handler))
        specs = _tool_specs()
        try:
            with patch.object(gw, "_client", return_value=client):
                ctx = task_context(SAMPLE_STATIC, "t-gem", "观察桌面")
                ctx["images"] = (FAKE_JPEG_1,)
                ctx["remaining_decisions"] = 6
                p1 = gw.decide(ctx, specs)
                r1 = _poll_reply(p1)
                gw.release()
                self.assertEqual(r1.thinking, "先用相机看清桌面")
                self.assertEqual(r1.value.code, "robo.show()")

                ctx["turns"].append(
                    Turn(
                        ToolBatch(1, [{"steps": 0, "name": "show", "arguments": {}}]),
                        {"status": "ok", "feedback": [{"call_id": 1, "step": 0, "name": "show", "status": "ok"}]},
                        (FAKE_JPEG_2,),
                        (1,),
                        code="robo.show()",
                        tool_call=r1.value.tool_call,
                    )
                )
                ctx["remaining_decisions"] = 5
                p2 = gw.decide(ctx, specs)
                r2 = _poll_reply(p2)
                gw.release()
                self.assertEqual(r2.value.finish, {"status": "completed"})

            b1, b2 = sent_bodies
            # Clean functionDeclarations schema, toolConfig ANY, no responseMimeType/responseJsonSchema
            self.assertNotIn("responseMimeType", b1["generationConfig"])
            self.assertNotIn("responseJsonSchema", b1["generationConfig"])
            self.assertEqual(b1["toolConfig"], {"functionCallingConfig": {"mode": "ANY"}})
            decls = b1["tools"][0]["functionDeclarations"]
            self.assertEqual([d["name"] for d in decls], ["run_python", "finish"])
            schema_keys = _recursive_keys([d["parameters"] for d in decls])
            self.assertFalse(schema_keys & {"additionalProperties", "minLength", "maxLength"})

            # Round 2 replays thought + thoughtSignature + functionCall, and responds in ONE user turn
            self.assertEqual([c["role"] for c in b2["contents"]], ["user", "model", "user"])
            model_parts = b2["contents"][1]["parts"]
            self.assertTrue(model_parts[0]["thought"])
            self.assertEqual(model_parts[1]["thoughtSignature"], "gem-sig-fc-1")
            self.assertEqual(model_parts[1]["functionCall"]["name"], "run_python")

            user_parts = b2["contents"][2]["parts"]
            self.assertIn("functionResponse", user_parts[0])
            self.assertEqual(user_parts[0]["functionResponse"]["name"], "run_python")
            self.assertIsInstance(user_parts[0]["functionResponse"]["response"], dict)
            self.assertEqual(user_parts[0]["functionResponse"]["response"]["batch_id"], 1)
            self.assertIn("text", user_parts[1])
            self.assertEqual(json.loads(user_parts[1]["text"])["remaining_decisions"], 5)
            self.assertEqual(user_parts[2]["inlineData"]["mimeType"], "image/jpeg")

            # Empty parts raises ProtocolError instead of replaying invalid empty model turn
            with self.assertRaises(ValueError):
                gw._parse({"candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": []}}]}, 9)
        finally:
            client.close()
            gw.close()

        # Dynamic mode emits user -> model(functionCall) -> user(functionResponse + inlineData)
        gw_dyn = ModelGateway(_provider("gemini"), context_mode="dynamic", action_mode="tool_calling")
        try:
            dyn_ctx = task_context(SAMPLE_STATIC, "t-gdyn", "动态")
            dyn_ctx["turns"] = [
                Turn(
                    ToolBatch(1, [{"steps": 0, "name": "show", "arguments": {}}]),
                    {"status": "ok", "feedback": [{"call_id": 1, "step": 0, "name": "show", "status": "ok"}]},
                    (FAKE_JPEG_1,),
                    (1,),
                    code="robo.show()",
                    tool_call=NativeToolCall("g1", "run_python", {"code": "robo.show()"}),
                )
            ]
            dyn_body = gw_dyn.build_main(dyn_ctx, specs)
            self.assertEqual([c["role"] for c in dyn_body["contents"]], ["user", "model", "user"])
            self.assertEqual(dyn_body["contents"][1]["parts"][0]["functionCall"]["name"], "run_python")
            self.assertIsInstance(dyn_body["contents"][2]["parts"][0]["functionResponse"]["response"], dict)
            self.assertEqual(dyn_body["contents"][2]["parts"][1]["inlineData"]["mimeType"], "image/jpeg")
        finally:
            gw_dyn.close()


class ToolCallingIsolatedRetryTests(unittest.TestCase):
    def _run_isolated_retry(self, wire_api: str, bad_response: dict, good_response: dict):
        sent_bodies: list[dict] = []
        replies = iter([bad_response, good_response])

        def handler(request: httpx.Request) -> httpx.Response:
            sent_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json=next(replies))

        gw = ModelGateway(
            _provider(wire_api, reasoning_effort="medium" if wire_api == "anthropic" else None),
            context_mode="full",
            action_mode="tool_calling",
        )
        client = httpx.Client(transport=httpx.MockTransport(handler))
        ctx = task_context(SAMPLE_STATIC, f"retry-{wire_api}", "重试测试")
        try:
            with patch.object(gw, "_client", return_value=client):
                pending = gw.decide(ctx, _tool_specs())
                reply = _poll_reply(pending)
                gw.release()
            return sent_bodies, reply, ctx["context_store"].messages
        finally:
            client.close()
            gw.close()

    def test_zero_tool_calls_isolated_retry_across_all_four_apis(self):
        for wire_api in ("chat_completions", "responses", "anthropic", "gemini"):
            with self.subTest(wire_api=wire_api):
                sent, reply, stored = self._run_isolated_retry(
                    wire_api,
                    _make_tool_call_response(wire_api, [], thinking="思考后忘了调工具"),
                    _make_tool_call_response(wire_api, [("ok_1", "run_python", {"code": "robo.show()"})]),
                )
                self.assertEqual(len(sent), 2)
                self.assertEqual(reply.value.code, "robo.show()")
                # Committed ContextStore is clean: only initial user + final valid assistant message(s)
                self.assertEqual(len(stored), 2)

                retry_body = sent[1]
                if wire_api == "chat_completions":
                    # [system, user, assistant(text), user(retry)]
                    self.assertEqual([m["role"] for m in retry_body["messages"]], ["system", "user", "assistant", "user"])
                elif wire_api == "responses":
                    # [user, reasoning, message, user(retry)]
                    self.assertEqual(retry_body["input"][-1]["role"], "user")
                elif wire_api == "anthropic":
                    self.assertEqual([m["role"] for m in retry_body["messages"]], ["user", "assistant", "user"])
                    # Preserved thinking block on failed assistant turn during retry
                    self.assertEqual(retry_body["messages"][1]["content"][0]["type"], "thinking")
                elif wire_api == "gemini":
                    self.assertEqual([c["role"] for c in retry_body["contents"]], ["user", "model", "user"])

    def test_multiple_tool_calls_isolated_retry_pairs_every_call_id_across_all_four_apis(self):
        two_calls = [
            ("dup_1", "run_python", {"code": "robo.show()"}),
            ("dup_2", "finish", {"status": "completed"}),
        ]
        for wire_api in ("chat_completions", "responses", "anthropic", "gemini"):
            with self.subTest(wire_api=wire_api):
                sent, reply, stored = self._run_isolated_retry(
                    wire_api,
                    _make_tool_call_response(wire_api, two_calls),
                    _make_tool_call_response(wire_api, [("ok_single", "run_python", {"code": "robo.show()"})]),
                )
                self.assertEqual(len(sent), 2)
                self.assertEqual(reply.value.code, "robo.show()")
                self.assertEqual(len(stored), 2)

                retry_body = sent[1]
                if wire_api == "chat_completions":
                    tail = retry_body["messages"][-2:]
                    self.assertEqual([(m["role"], m["tool_call_id"]) for m in tail], [("tool", "dup_1"), ("tool", "dup_2")])
                elif wire_api == "responses":
                    tail = retry_body["input"][-2:]
                    self.assertEqual(
                        [(m["type"], m["call_id"]) for m in tail],
                        [("function_call_output", "dup_1"), ("function_call_output", "dup_2")],
                    )
                elif wire_api == "anthropic":
                    self.assertEqual([m["role"] for m in retry_body["messages"]], ["user", "assistant", "user"])
                    results = retry_body["messages"][-1]["content"]
                    self.assertEqual(len(results), 2)
                    self.assertEqual(
                        [(b["type"], b["tool_use_id"], b["is_error"]) for b in results],
                        [("tool_result", "dup_1", True), ("tool_result", "dup_2", True)],
                    )
                elif wire_api == "gemini":
                    self.assertEqual([c["role"] for c in retry_body["contents"]], ["user", "model", "user"])
                    parts = retry_body["contents"][-1]["parts"]
                    self.assertEqual(len(parts), 2)
                    self.assertEqual(
                        [p["functionResponse"]["name"] for p in parts],
                        ["run_python", "finish"],
                    )
                    self.assertTrue(all(isinstance(p["functionResponse"]["response"], dict) for p in parts))

    def test_syntax_error_and_failed_finish_missing_message_isolated_retry_across_all_four_apis(self):
        invalid_scenarios = [
            ("syntax_error", [("bad_syn", "run_python", {"code": "def broken(:"})]),
            ("failed_no_msg", [("bad_fin", "finish", {"status": "failed"})]),
        ]
        for label, bad_call in invalid_scenarios:
            cid, cname, _ = bad_call[0]
            for wire_api in ("chat_completions", "responses", "anthropic", "gemini"):
                with self.subTest(scenario=label, wire_api=wire_api):
                    sent, reply, stored = self._run_isolated_retry(
                        wire_api,
                        _make_tool_call_response(wire_api, bad_call),
                        _make_tool_call_response(wire_api, [("good_1", "finish", {"status": "completed"})]),
                    )
                    self.assertEqual(len(sent), 2)
                    self.assertEqual(reply.value.finish, {"status": "completed"})
                    self.assertEqual(len(stored), 2)

                    retry_body = sent[1]
                    if wire_api == "chat_completions":
                        self.assertEqual(retry_body["messages"][-1]["role"], "tool")
                        self.assertEqual(retry_body["messages"][-1]["tool_call_id"], cid)
                    elif wire_api == "responses":
                        self.assertEqual(retry_body["input"][-1]["type"], "function_call_output")
                        self.assertEqual(retry_body["input"][-1]["call_id"], cid)
                    elif wire_api == "anthropic":
                        self.assertEqual([m["role"] for m in retry_body["messages"]], ["user", "assistant", "user"])
                        blk = retry_body["messages"][-1]["content"][0]
                        self.assertEqual((blk["type"], blk["tool_use_id"], blk["is_error"]), ("tool_result", cid, True))
                    elif wire_api == "gemini":
                        self.assertEqual([c["role"] for c in retry_body["contents"]], ["user", "model", "user"])
                        fr = retry_body["contents"][-1]["parts"][0]["functionResponse"]
                        self.assertEqual(fr["name"], cname)
                        self.assertEqual(fr["response"]["status"], "error")

    def test_double_invalid_tool_call_raises_non_retryable_gateway_error_without_commit(self):
        replies = iter(
            [
                _make_tool_call_response("chat_completions", [("c1", "run_python", {"code": "def bad(:"})]),
                _make_tool_call_response("chat_completions", [("c2", "finish", {"status": "failed"})]),
            ]
        )
        gw = ModelGateway(_provider("chat_completions"), context_mode="full", action_mode="tool_calling")
        client = httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=next(replies))))
        ctx = task_context(SAMPLE_STATIC, "t-double-bad", "连续无效")
        try:
            with patch.object(gw, "_client", return_value=client):
                pending = gw.decide(ctx, _tool_specs())
                with self.assertRaises(GatewayError) as raised:
                    _poll_reply(pending)
                self.assertFalse(raised.exception.retry_decision)
                self.assertEqual(ctx["context_store"].messages, [])
        finally:
            client.close()
            gw.close()


class ToolCallingLoopDiscardedAndRecoveryTests(unittest.TestCase):
    def _run_loop_with_mock_http(
        self,
        wire_api: str,
        context_mode: str,
        responses: list[dict],
        *,
        bridge: WarningBridge,
        take_guidance=None,
        on_request=None,
    ):
        sent_bodies: list[dict] = []
        reply_iter = iter(responses)

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            sent_bodies.append(body)
            if on_request is not None:
                on_request(len(sent_bodies), body)
            return httpx.Response(200, json=next(reply_iter))

        gw = ModelGateway(_provider(wire_api), context_mode=context_mode, action_mode="tool_calling")
        client = httpx.Client(transport=httpx.MockTransport(handler))
        events = EventLog()
        info = bridge.get_info("all").payload["static"]
        suite = HarnessToolSuite(bridge, events, static_info=info, full_feedback=(context_mode == "full"))
        dispatcher = suite.for_task("task-loop")
        loop = AgentLoop(
            gw,
            dispatcher,
            "task-loop",
            "测试中断与重规划",
            static_info=info,
            max_decisions=10,
            tool_specs=suite.specs,
            initial_state=bridge.get_info("state").payload["state"],
            take_guidance=take_guidance,
            action_mode="tool_calling",
        )
        finish = None
        try:
            with patch.object(gw, "_client", return_value=client), redirect_stdout(io.StringIO()):
                for _ in range(10):
                    finish = loop.step()
                    if finish is not None:
                        break
            return sent_bodies, finish, loop
        finally:
            client.close()
            gw.close()

    def test_discarded_decision_on_user_guidance_pairs_tool_call_in_full_and_dynamic(self):
        for wire_api in ("chat_completions", "responses", "anthropic", "gemini"):
            for context_mode in ("full", "dynamic"):
                with self.subTest(wire_api=wire_api, context_mode=context_mode):
                    bridge = WarningBridge()
                    guidance_queue: list[str] = []

                    def on_req(call_no: int, _body: dict):
                        # User types guidance while Round 1 model response is in flight
                        if call_no == 1:
                            guidance_queue.append("改为先看腕部相机")

                    def take_guidance():
                        if not guidance_queue:
                            return ()
                        out = tuple(guidance_queue)
                        guidance_queue.clear()
                        return out

                    sent, finish, _loop = self._run_loop_with_mock_http(
                        wire_api,
                        context_mode,
                        [
                            # Round 1 returns finish (also tests discarding native finish!)
                            _make_tool_call_response(wire_api, [("call_disc_g", "finish", {"status": "completed"})]),
                            # Round 2 obeys new guidance and completes
                            _make_tool_call_response(wire_api, [("call_ok_g", "finish", {"status": "completed"})]),
                        ],
                        bridge=bridge,
                        take_guidance=take_guidance,
                        on_request=on_req,
                    )
                    self.assertEqual(finish, {"status": "completed"})
                    self.assertEqual(len(sent), 2)
                    b2 = sent[1]

                    if wire_api == "chat_completions":
                        roles = [m["role"] for m in b2["messages"]]
                        if context_mode == "full":
                            self.assertEqual(roles, ["system", "user", "assistant", "tool", "user"])
                            receipt = json.loads(b2["messages"][3]["content"])
                            extra = json.loads(b2["messages"][4]["content"][0]["text"])
                            self.assertEqual(b2["messages"][3]["tool_call_id"], "call_disc_g")
                            self.assertEqual(extra["user_guidance"], ["改为先看腕部相机"])
                            self.assertEqual(extra["discarded_decision"], 1)
                        else:
                            self.assertEqual(roles, ["system", "user", "assistant", "tool"])
                            receipt = json.loads(b2["messages"][3]["content"])
                            initial = json.loads(b2["messages"][1]["content"][0]["text"])
                            self.assertEqual(initial["user_guidance"], ["改为先看腕部相机"])
                            self.assertEqual(initial["discarded_decision"], 1)
                        self.assertEqual(receipt["result"]["status"], "discarded")
                        self.assertEqual(receipt["result"]["reason"], "user_guidance")
                    elif wire_api == "responses":
                        inp = b2["input"]
                        self.assertEqual(inp[1]["type"], "function_call")
                        self.assertEqual(inp[2]["type"], "function_call_output")
                        self.assertEqual(inp[2]["call_id"], "call_disc_g")
                        receipt = json.loads(inp[2]["output"])
                        self.assertEqual(receipt["result"]["status"], "discarded")
                    elif wire_api == "anthropic":
                        self.assertEqual([m["role"] for m in b2["messages"]], ["user", "assistant", "user"])
                        tr = b2["messages"][2]["content"][0]
                        self.assertEqual(tr["type"], "tool_result")
                        self.assertEqual(tr["tool_use_id"], "call_disc_g")
                        receipt = json.loads(tr["content"][0]["text"])
                        self.assertEqual(receipt["result"]["status"], "discarded")
                    elif wire_api == "gemini":
                        self.assertEqual([c["role"] for c in b2["contents"]], ["user", "model", "user"])
                        fr = b2["contents"][2]["parts"][0]["functionResponse"]
                        self.assertEqual(fr["name"], "finish")
                        self.assertEqual(fr["response"]["result"]["status"], "discarded")

    def test_discarded_decision_on_warnings_pairs_tool_call_and_reindexes_errors(self):
        for wire_api in ("chat_completions", "responses", "anthropic", "gemini"):
            for context_mode in ("full", "dynamic"):
                with self.subTest(wire_api=wire_api, context_mode=context_mode):
                    bridge = WarningBridge()

                    def on_req(call_no: int, _body: dict):
                        if call_no == 1:
                            bridge.left_pos = [-0.25, 0.35, 0.88]
                            bridge.async_warnings.append(
                                {"code": "object_dropped", "arm": "left", "message": "物体滑落"}
                            )

                    sent, finish, _loop = self._run_loop_with_mock_http(
                        wire_api,
                        context_mode,
                        [
                            _make_tool_call_response(wire_api, [("call_disc_w", "run_python", {"code": "robo.move(arm='left', position_m=[0,0.3,0.9])"})]),
                            _make_tool_call_response(wire_api, [("call_ok_w", "finish", {"status": "completed"})]),
                        ],
                        bridge=bridge,
                        on_request=on_req,
                    )
                    self.assertEqual(finish, {"status": "completed"})
                    self.assertEqual(bridge.move_calls, 0)  # Discarded call never executed!
                    self.assertEqual(len(sent), 2)
                    b2 = sent[1]

                    if wire_api == "chat_completions":
                        self.assertEqual(
                            [m["role"] for m in b2["messages"]],
                            ["system", "user", "assistant", "tool", "user"],
                        )
                        self.assertEqual(b2["messages"][3]["tool_call_id"], "call_disc_w")
                        receipt = json.loads(b2["messages"][3]["content"])
                        self.assertEqual(receipt["result"]["status"], "discarded")
                        self.assertEqual(receipt["result"]["reason"], "warnings")
                        # Warning error is placed AFTER the discarded turn (NOT in Round 0 user msg!)
                        first_user = json.loads(b2["messages"][1]["content"][0]["text"])
                        self.assertNotIn("errors", first_user)
                        tail_user = json.loads(b2["messages"][4]["content"][0]["text"])
                        self.assertEqual(tail_user["errors"][0]["warnings"][0]["code"], "object_dropped")
                        if context_mode == "full":
                            self.assertEqual(
                                tail_user["state"]["arms"]["left"]["tcp"]["position_m"],
                                [-0.25, 0.35, 0.88],
                            )
                        else:
                            self.assertEqual(
                                first_user["state"]["arms"]["left"]["tcp"]["position_m"],
                                [-0.25, 0.35, 0.88],
                            )
                    elif wire_api == "responses":
                        inp = b2["input"]
                        self.assertEqual(inp[2]["type"], "function_call_output")
                        self.assertEqual(inp[2]["call_id"], "call_disc_w")
                        self.assertEqual(inp[3]["role"], "user")
                        tail = json.loads(inp[3]["content"][0]["text"])
                        self.assertEqual(tail["errors"][0]["warnings"][0]["code"], "object_dropped")
                    elif wire_api == "anthropic":
                        self.assertEqual([m["role"] for m in b2["messages"]], ["user", "assistant", "user"])
                        blocks = b2["messages"][2]["content"]
                        self.assertEqual(blocks[0]["tool_use_id"], "call_disc_w")
                        tail = json.loads(blocks[1]["text"])
                        self.assertEqual(tail["errors"][0]["warnings"][0]["code"], "object_dropped")
                    elif wire_api == "gemini":
                        self.assertEqual([c["role"] for c in b2["contents"]], ["user", "model", "user"])
                        parts = b2["contents"][2]["parts"]
                        self.assertEqual(parts[0]["functionResponse"]["response"]["result"]["reason"], "warnings")
                        tail = json.loads(parts[1]["text"])
                        self.assertEqual(tail["errors"][0]["warnings"][0]["code"], "object_dropped")

    def test_retryable_gateway_error_preserves_uncommitted_turn_and_recovers(self):
        bridge = WarningBridge()
        # Round 1: valid run_python -> Round 2: truncated finish_reason="length" (retryable) -> Round 3: finish
        responses = [
            _make_tool_call_response("chat_completions", [("c_r1", "run_python", {"code": "robo.show()"})]),
            {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": ""}}]},
            _make_tool_call_response("chat_completions", [("c_r3", "finish", {"status": "completed"})]),
        ]
        sent, finish, _loop = self._run_loop_with_mock_http(
            "chat_completions",
            "full",
            responses,
            bridge=bridge,
        )
        self.assertEqual(finish, {"status": "completed"})
        self.assertEqual(len(sent), 3)
        # Round 3 still pairs c_r1 cleanly AND carries Round 2's retryable error in the trailing user message
        b3 = sent[2]
        self.assertEqual([m["role"] for m in b3["messages"]], ["system", "user", "assistant", "tool", "user"])
        self.assertEqual(b3["messages"][3]["tool_call_id"], "c_r1")
        extra = json.loads(b3["messages"][4]["content"][0]["text"])
        self.assertEqual(len(extra["errors"]), 1)
        self.assertEqual(b3["messages"][4]["content"][1]["type"], "image_url")

    def test_multi_turn_moved_arms_receipt_works_in_full_and_dynamic_modes(self):
        for context_mode in ("full", "dynamic"):
            with self.subTest(context_mode=context_mode):
                bridge = WarningBridge()
                responses = [
                    # Round 1: show + locate + move + grip in same cell -> feedback(show, locate) + moved_arms + 1 image
                    _make_tool_call_response(
                        "chat_completions",
                        [
                            (
                                "c_m1",
                                "run_python",
                                {
                                    "code": (
                                        "robo.show()\n"
                                        'cube = robo.locate("红色方块")["objects"][0]\n'
                                        'robo.move(arm="left", position_m=cube["position_m"])\n'
                                        'robo.grip(arm="left", opening_m=0.04)\n'
                                    )
                                },
                            )
                        ],
                    ),
                    # Round 2: pure routine move + grip loop -> moved_arms only, NO feedback key, 0 images
                    _make_tool_call_response(
                        "chat_completions",
                        [
                            (
                                "c_m2",
                                "run_python",
                                {
                                    "code": (
                                        'robo.move(arm="left", position_m=[0.1, 0.32, 0.88])\n'
                                        'robo.move(arm="left", position_m=[0.15, 0.32, 0.89])\n'
                                        'robo.grip(arm="left", opening_m=0.08)\n'
                                    )
                                },
                            )
                        ],
                    ),
                    # Round 3: final show -> in dynamic mode deduplicates Round 1's show image while preserving moved_arms
                    _make_tool_call_response(
                        "chat_completions",
                        [("c_m3", "run_python", {"code": "robo.show()\n"})],
                    ),
                    _make_tool_call_response(
                        "chat_completions",
                        [("c_m4", "finish", {"status": "completed"})],
                    ),
                ]
                sent, finish, _loop = self._run_loop_with_mock_http(
                    "chat_completions",
                    context_mode,
                    responses,
                    bridge=bridge,
                )
                self.assertEqual(finish, {"status": "completed"})
                self.assertEqual(len(sent), 4)

                # Inspect Round 4 request (contains all 3 completed tool turns)
                b4 = sent[3]
                tool_msgs = [m for m in b4["messages"] if m["role"] == "tool"]
                self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["c_m1", "c_m2", "c_m3"])
                r1 = json.loads(tool_msgs[0]["content"])["result"]
                r2 = json.loads(tool_msgs[1]["content"])["result"]
                r3 = json.loads(tool_msgs[2]["content"])["result"]

                # Round 1: moved_arms kept; routine move/grip excluded from feedback
                self.assertEqual(r1["moved_arms"]["left"]["moves"], 1)
                self.assertEqual(r1["moved_arms"]["left"]["grips"], 1)
                self.assertEqual(r1["moved_arms"]["left"]["opening_m"], 0.04)
                r1_fb_names = [item["name"] for item in r1["feedback"]]
                if context_mode == "full":
                    self.assertEqual(r1_fb_names, ["show", "locate"])
                else:
                    # Dynamic mode deduplicated Round 1's show while retaining locate + moved_arms!
                    self.assertEqual(r1_fb_names, ["locate"])

                # Round 2: pure motion cell has moved_arms and omits empty feedback
                self.assertNotIn("feedback", r2)
                self.assertEqual(r2["moved_arms"]["left"]["moves"], 2)
                self.assertEqual(r2["moved_arms"]["left"]["grips"], 1)
                self.assertEqual(r2["moved_arms"]["left"]["tcp"]["position_m"], [0.15, 0.32, 0.89])
                self.assertEqual(r2["moved_arms"]["left"]["opening_m"], 0.08)

                # Round 3: latest show kept with image attached
                self.assertEqual([item["name"] for item in r3["feedback"]], ["show"])
                self.assertEqual(b4["messages"][-1]["role"], "user")
                self.assertEqual(b4["messages"][-1]["content"][1]["type"], "image_url")
                if context_mode == "dynamic":
                    # Only initial image (if any) + Round 3 show image; Round 1's show image was deduplicated
                    post_tool_images = [
                        part
                        for m in b4["messages"][2:]
                        if m["role"] == "user" and isinstance(m["content"], list)
                        for part in m["content"]
                        if part.get("type") == "image_url"
                    ]
                    self.assertEqual(len(post_tool_images), 1)


class ToolCallingEndToEndTests(unittest.TestCase):
    def test_check_api_and_demo_session_in_tool_calling_mode(self):
        bridge = FakeCodeBridge()
        config = {
            **DEFAULTS,
            "runtime": {**DEFAULTS["runtime"], "action_mode": "tool_calling"},
        }
        with redirect_stdout(io.StringIO()):
            check = run_session(config, bridge=bridge, demo=True, once=True, check_api=True, action_mode="tool_calling")
        self.assertTrue(check["success"])
        self.assertTrue(check["api_checked"]["main"])
        self.assertTrue(check["api_checked"]["backend_show"])
        self.assertTrue(check["api_checked"]["backend_locate"])

        with redirect_stdout(io.StringIO()):
            res = run_session(
                config,
                bridge=bridge,
                demo=True,
                once=True,
                initial_task="把红色方块放进青绿色盒子",
                action_mode="tool_calling",
            )
        self.assertTrue(res["success"])
        self.assertEqual(res["action_mode"], "tool_calling")
        self.assertGreater(res["actions_executed"], 0)
        self.assertLessEqual(res["model_rounds"], 3)

    def test_check_api_with_real_gateway_supports_native_finish_and_robo_finish_fallback(self):
        for round2_call in (
            [("ck_2", "finish", {"status": "completed"})],
            [("ck_2", "run_python", {"code": 'robo.finish("completed")'})],
        ):
            with self.subTest(round2=round2_call[0][1]):
                bridge = FakeCodeBridge()
                sent_bodies: list[dict] = []
                replies = iter(
                    [
                        _make_tool_call_response("anthropic", [("ck_1", "run_python", {"code": 'robo.show(camera="cam_head")'})]),
                        _make_tool_call_response("anthropic", round2_call),
                    ]
                )

                def handler(request: httpx.Request) -> httpx.Response:
                    sent_bodies.append(json.loads(request.content.decode("utf-8")))
                    return httpx.Response(200, json=next(replies))

                gw = ModelGateway(_provider("anthropic", reasoning_effort="medium"), context_mode="full", action_mode="tool_calling")
                client = httpx.Client(transport=httpx.MockTransport(handler))
                try:
                    with patch.object(gw, "_client", return_value=client), redirect_stdout(io.StringIO()):
                        harness = Harness(bridge, gw, DEFAULTS, EventLog(), action_mode="tool_calling")
                        out = harness.check_api()
                    self.assertTrue(out["success"])
                    self.assertTrue(out["api_checked"]["main"])
                    self.assertEqual(len(sent_bodies), 2)
                    # Round 2 sent paired tool_result with show image and cache_control on tool_result
                    r2_msgs = sent_bodies[1]["messages"]
                    self.assertEqual([m["role"] for m in r2_msgs], ["user", "assistant", "user"])
                    self.assertEqual(r2_msgs[2]["content"][0]["tool_use_id"], "ck_1")
                    self.assertEqual(r2_msgs[2]["content"][0]["content"][1]["type"], "image")
                    self.assertEqual(r2_msgs[2]["content"][0]["cache_control"], {"type": "ephemeral"})
                finally:
                    client.close()
                    gw.close()

        # Round 1 returning finish instead of run_python fails check_api main check cleanly
        bridge = FakeCodeBridge()
        gw_fail = ModelGateway(_provider("chat_completions"), context_mode="full", action_mode="tool_calling")
        client_fail = httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, json=_make_tool_call_response("chat_completions", [("ck_bad", "finish", {"status": "completed"})]))
            )
        )
        try:
            with patch.object(gw_fail, "_client", return_value=client_fail), redirect_stdout(io.StringIO()):
                harness = Harness(bridge, gw_fail, DEFAULTS, EventLog(), action_mode="tool_calling")
                out = harness.check_api()
            self.assertFalse(out["success"])
            self.assertFalse(out["api_checked"]["main"])
        finally:
            client_fail.close()
            gw_fail.close()

    def test_p0_check_api_blocks_robot_motion_in_round1_and_round2(self):
        # Round 1 trying to move must NOT reach bridge.execute_actions
        bridge1 = FakeCodeBridge()
        gw1 = ModelGateway(_provider("chat_completions"), context_mode="full", action_mode="tool_calling")
        client1 = httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    json=_make_tool_call_response(
                        "chat_completions",
                        [("ck_move", "run_python", {"code": 'robo.move(arm="left", position_m=[0.0, 0.3, 0.9])'})],
                    ),
                )
            )
        )
        try:
            with patch.object(gw1, "_client", return_value=client1), redirect_stdout(io.StringIO()):
                out1 = Harness(bridge1, gw1, DEFAULTS, EventLog(), action_mode="tool_calling").check_api()
            self.assertFalse(out1["success"])
            self.assertFalse(out1["api_checked"]["main"])
            self.assertEqual(bridge1.move_calls, 0)
            self.assertEqual(bridge1.action_batches, [])
        finally:
            client1.close()
            gw1.close()

        # Round 2 fallback code trying to move before robo.finish must also be blocked
        bridge2 = FakeCodeBridge()
        replies2 = iter(
            [
                _make_tool_call_response("chat_completions", [("ck_r1", "run_python", {"code": "robo.show()"})]),
                _make_tool_call_response(
                    "chat_completions",
                    [
                        (
                            "ck_r2",
                            "run_python",
                            {"code": 'robo.move(arm="left", position_m=[0.0, 0.3, 0.9])\nrobo.finish("completed")'},
                        )
                    ],
                ),
            ]
        )
        gw2 = ModelGateway(_provider("chat_completions"), context_mode="full", action_mode="tool_calling")
        client2 = httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=next(replies2))))
        try:
            with patch.object(gw2, "_client", return_value=client2), redirect_stdout(io.StringIO()):
                out2 = Harness(bridge2, gw2, DEFAULTS, EventLog(), action_mode="tool_calling").check_api()
            self.assertFalse(out2["success"])
            self.assertFalse(out2["api_checked"]["main"])
            self.assertEqual(bridge2.move_calls, 0)
            self.assertEqual(bridge2.action_batches, [])
        finally:
            client2.close()
            gw2.close()

    def test_p0_emergency_stop_called_consistently_across_single_parallel_and_json_faults(self):
        from bridge.protocol import BridgeControlFault

        for label, action_mode, reply_payload in (
            (
                "python_single_move",
                "tool_calling",
                _make_tool_call_response(
                    "chat_completions",
                    [("c_s", "run_python", {"code": 'robo.move(arm="left", position_m=[0.0, 0.3, 0.9])'})],
                ),
            ),
            (
                "python_parallel_move",
                "tool_calling",
                _make_tool_call_response(
                    "chat_completions",
                    [
                        (
                            "c_p",
                            "run_python",
                            {"code": 'robo.parallel(robo.move_cmd(arm="left", position_m=[0.0, 0.3, 0.9]))'},
                        )
                    ],
                ),
            ),
            (
                "json_batch_move",
                "json",
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {"tools": [{"name": "move", "arguments": {"arm": "left", "position_m": [0.0, 0.3, 0.9]}, "steps": 0}]}
                                ),
                            },
                        }
                    ]
                },
            ),
        ):
            with self.subTest(path=label):
                class FaultCountingBridge(FakeCodeBridge):
                    def __init__(self):
                        super().__init__()
                        self.stop_calls = 0

                    def execute_actions(self, commands, *, batch_id=None, step=None, task_id=None):
                        raise BridgeControlFault("servo overcurrent")

                    def emergency_stop(self, reason=""):
                        self.stop_calls += 1
                        return {"status": "ok", "reason": reason}

                bridge = FaultCountingBridge()
                gw = ModelGateway(_provider("chat_completions"), context_mode="full", action_mode=action_mode)
                client = httpx.Client(
                    transport=httpx.MockTransport(lambda _r, p=reply_payload: httpx.Response(200, json=p))
                )
                try:
                    with patch.object(gw, "_client", return_value=client), redirect_stdout(io.StringIO()):
                        res = Harness(bridge, gw, DEFAULTS, EventLog(), action_mode=action_mode).run_task("测试急停")
                    self.assertFalse(res["success"])
                    self.assertTrue(res["requires_restart"])
                    self.assertEqual(bridge.stop_calls, 1)
                finally:
                    client.close()
                    gw.close()

    def test_p0_prompt_handles_camera_list_and_documents_static_info_and_move_kw_only(self):
        static_with_cam_list = {
            **SAMPLE_STATIC,
            "arms": {"arm_a": SAMPLE_STATIC["arms"]["left"], "arm_b": SAMPLE_STATIC["arms"]["right"]},
            "cameras": ["cam_head", "left_wrist"],
        }
        specs = build_tool_specs(static_with_cam_list, supports_get_info=True, supports_wait=True)
        prompt = build_system_prompt(static_with_cam_list, specs, full_context=True, action_mode="tool_calling")
        self.assertIn('arm="arm_a"|"arm_b", *, position_m=None', prompt)
        self.assertIn("robo.move_cmd(", prompt)
        self.assertIn("robo.grip_cmd(", prompt)
        self.assertIn('robo.static_info["arms"][arm]', prompt)

    def test_p1_validate_code_syntax_runs_compile_and_rejects_top_level_return_break(self):
        for bad_code in ("return 1", "break", "continue", "await robo.show()"):
            with self.subTest(code=bad_code):
                with self.assertRaises(InvalidModelToolCall):
                    validate_native_tool_call("c_syn", "run_python", {"code": bad_code})

    def test_p1_gateway_sanitizes_malformed_json_args_in_retry_and_reports_length_truncation(self):
        sent_bodies: list[dict] = []
        replies = iter(
            [
                _make_tool_call_response("chat_completions", [("c_bad_json", "run_python", '{"code": "x = 1')]),
                _make_tool_call_response("chat_completions", [("c_ok", "finish", {"status": "completed"})]),
            ]
        )

        def handler(request: httpx.Request) -> httpx.Response:
            sent_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json=next(replies))

        gw = ModelGateway(_provider("chat_completions"), context_mode="full", action_mode="tool_calling")
        client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            with patch.object(gw, "_client", return_value=client):
                ctx = task_context(SAMPLE_STATIC, "t-bad-args", "测试畸形参数重试")
                reply = _poll_reply(gw.decide(ctx, _tool_specs()))
                gw.release()
            self.assertEqual(reply.value.finish, {"status": "completed"})
            self.assertEqual(len(sent_bodies), 2)
            # Replayed assistant tool_call arguments MUST be valid JSON
            replayed_args = sent_bodies[1]["messages"][2]["tool_calls"][0]["function"]["arguments"]
            parsed = json.loads(replayed_args)
            self.assertIn("_invalid_arguments", parsed)

            # Truncation reports finish_reason=length clearly
            with self.assertRaisesRegex(ValueError, "finish_reason=length"):
                gw._parse({"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": ""}}]}, 9)
        finally:
            client.close()
            gw.close()

    def test_p1_full_state_a_b_a_and_in_tool_warning_refresh_and_initial_warnings(self):
        class ABAWarningBridge(WarningBridge):
            def __init__(self):
                super().__init__()
                self.state_queries = 0
                self.first_show_warn = True
                self.drop_on_move = False

            def show(self, camera=None, *, call_id=None, batch_id=None, step=None, task_id=None):
                res = super().show(camera, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
                if self.first_show_warn:
                    self.first_show_warn = False
                    return ToolResult(res.payload, images=res.images, warnings=({"code": "camera_glare", "message": "强反光"},))
                return res

            def get_info(self, scope="all", *, call_id=None, batch_id=None, step=None, task_id=None):
                if scope == "state":
                    self.state_queries += 1
                return super().get_info(scope, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)

            def move(self, arguments, *, call_id=None, batch_id=None, step=None, task_id=None):
                res = super().move(arguments, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
                if self.drop_on_move:
                    self.drop_on_move = False
                    # Simulate arm drifted back to initial position A while dropping object!
                    self.left_pos = [-0.2, 0.3, 0.9]
                    return ToolResult(res.payload, warnings=({"code": "object_dropped", "arm": "left", "message": "物体滑落"},))
                self.left_pos = list(arguments.get("position_m") or self.left_pos)
                return res

        bridge = ABAWarningBridge()
        bridge.drop_on_move = True
        sent_bodies: list[dict] = []
        replies = iter(
            [
                _make_tool_call_response("chat_completions", [("c1", "run_python", {"code": 'robo.move(arm="left", position_m=[0.1, 0.3, 0.9])'})]),
                _make_tool_call_response("chat_completions", [("c2", "finish", {"status": "completed"})]),
            ]
        )

        def handler(request: httpx.Request) -> httpx.Response:
            sent_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json=next(replies))

        gw = ModelGateway(_provider("chat_completions"), context_mode="full", action_mode="tool_calling")
        client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            with patch.object(gw, "_client", return_value=client), redirect_stdout(io.StringIO()):
                res = Harness(bridge, gw, DEFAULTS, EventLog(), action_mode="tool_calling").run_task("测试告警状态刷新")
            self.assertTrue(res["success"])
            # Initial show warning was NOT dropped!
            first_user = json.loads(sent_bodies[0]["messages"][1]["content"][0]["text"])
            self.assertEqual(first_user["errors"][0]["warnings"][0]["code"], "camera_glare")
            # In-tool warning triggered state refresh AND A->B->A corrective state was NOT suppressed!
            self.assertGreaterEqual(bridge.state_queries, 2)
            second_tail = json.loads(sent_bodies[1]["messages"][-1]["content"][0]["text"])
            self.assertIn("state", second_tail)
            self.assertEqual(second_tail["state"]["arms"]["left"]["tcp"]["position_m"], [-0.2, 0.3, 0.9])
        finally:
            client.close()
            gw.close()

    def test_p1_dynamic_preserves_initial_view_and_state_handles_failed_show_exact_images_and_gemini_sig(self):
        # 1. Dynamic preserves initial image & initial state after move-only Round 1
        bridge = WarningBridge()
        sent_bodies: list[dict] = []
        replies = iter(
            [
                _make_tool_call_response("chat_completions", [("d1", "run_python", {"code": 'robo.move(arm="left", position_m=[0.0, 0.3, 0.9])'})]),
                _make_tool_call_response("chat_completions", [("d2", "finish", {"status": "completed"})]),
            ]
        )

        def handler(request: httpx.Request) -> httpx.Response:
            sent_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json=next(replies))

        gw = ModelGateway(_provider("chat_completions"), context_mode="dynamic", action_mode="tool_calling")
        client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            with patch.object(gw, "_client", return_value=client), redirect_stdout(io.StringIO()):
                res = Harness(bridge, gw, DEFAULTS, EventLog(), action_mode="tool_calling").run_task("动态保留初态")
            self.assertTrue(res["success"])
            r2_user0 = sent_bodies[1]["messages"][1]["content"]
            r2_payload = json.loads(r2_user0[0]["text"])
            self.assertIn("state", r2_payload)
            self.assertEqual(r2_user0[1]["type"], "image_url")
        finally:
            client.close()
            gw.close()

        # 2. Failed show does NOT evict prior valid show; exact image_call_ids prevents measure/show misalignment
        gw_dyn = ModelGateway(_provider("chat_completions"), context_mode="dynamic", action_mode="tool_calling")
        try:
            ctx = task_context(SAMPLE_STATIC, "t-img-bind", "图片绑定")
            ctx["turns"] = [
                Turn(
                    ToolBatch(1, [{"steps": 0, "name": "measure", "arguments": {"points": [{"xy": [0.5, 0.5]}], "annotate": True}}, {"steps": 1, "name": "show", "arguments": {"camera": "cam_head"}}]),
                    {"status": "ok", "feedback": [{"call_id": 1, "step": 0, "name": "measure", "status": "ok"}, {"call_id": 2, "step": 1, "name": "show", "status": "ok", "camera": "cam_head"}]},
                    (FAKE_JPEG_1,),  # measure returned 0 images, show returned FAKE_JPEG_1!
                    (1, 2),
                    code="robo.measure(points=[[0.5,0.5]]); robo.show()",
                    tool_call=NativeToolCall("c1", "run_python", {"code": "robo.measure(points=[[0.5,0.5]]); robo.show()"}),
                    image_call_ids=(2,),
                ),
                Turn(
                    ToolBatch(2, [{"steps": 0, "name": "show", "arguments": {"camera": "cam_head"}}]),
                    {"status": "error", "code": "camera_busy", "feedback": [{"call_id": 3, "step": 0, "name": "show", "status": "error", "code": "camera_busy"}]},
                    (),
                    (3,),
                    code="robo.show()",
                    tool_call=NativeToolCall("c2", "run_python", {"code": "robo.show()"}),
                    image_call_ids=(),
                ),
            ]
            body = gw_dyn.build_main(ctx, _tool_specs())
            # Turn 1's valid show image MUST be preserved because Turn 2's show failed!
            img_parts = [p for m in body["messages"] if isinstance(m.get("content"), list) for p in m["content"] if p.get("type") == "image_url"]
            self.assertEqual(len(img_parts), 1)
        finally:
            gw_dyn.close()

        # 3. Gemini dynamic mode preserves thoughtSignature and native functionCall id
        gw_gem = ModelGateway(_provider("gemini", reasoning_effort="high"), context_mode="dynamic", action_mode="tool_calling")
        try:
            raw_gem_resp = {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "思考中", "thought": True},
                                {
                                    "thoughtSignature": "sig-gemini-3",
                                    "functionCall": {"id": "gem_native_1", "name": "run_python", "args": {"code": "robo.show()"}},
                                },
                            ],
                        },
                    }
                ]
            }
            dec = gw_gem._parse(raw_gem_resp, 1)
            self.assertEqual(dec.tool_call.raw_id, "gem_native_1")
            self.assertEqual(dec.tool_call.thought_signature, "sig-gemini-3")
            gctx = task_context(SAMPLE_STATIC, "t-gem-dyn", "测试签名")
            gctx["turns"] = [Turn(ToolBatch(1, []), {"status": "ok"}, (), (), code="robo.show()", tool_call=dec.tool_call)]
            gbody = gw_gem.build_main(gctx, _tool_specs())
            fc_part = gbody["contents"][1]["parts"][0]
            fr_part = gbody["contents"][2]["parts"][0]
            self.assertEqual(fc_part["thoughtSignature"], "sig-gemini-3")
            self.assertEqual(fc_part["functionCall"]["id"], "gem_native_1")
            self.assertEqual(fr_part["functionResponse"]["id"], "gem_native_1")
        finally:
            gw_gem.close()

    def test_p1_locate_false_capability_hides_locate_from_specs_and_prompt(self):
        static_no_locate = {**SAMPLE_STATIC, "capabilities": {"get_info": True, "locate": False, "measure": True}}
        bridge = FakeCodeBridge()
        suite = HarnessToolSuite(bridge, EventLog(), static_info=static_no_locate)
        self.assertNotIn("locate", suite.specs)
        prompt = build_system_prompt(static_no_locate, suite.specs, full_context=True, action_mode="tool_calling")
        self.assertNotIn("robo.locate", prompt)


if __name__ == "__main__":
    unittest.main()
