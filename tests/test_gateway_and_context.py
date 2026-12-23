"""Main ModelGateway wire protocol, KV-Cache prefix stability, delta sync, and connection pooling tests."""

import json
import unittest
from unittest.mock import patch

import httpx

from bridge.protocol import ToolBatch
from harness.config import PROVIDER_DEFAULTS, validate_provider
from harness.context import ContextStore, ImageStore, state_changed
from harness.events import input_token_usage, reasoning_token_count
from harness.gateway import ANTHROPIC_VERSION, GatewayError, ModelGateway, extract_thinking
from harness.prompt import build_system_prompt
from harness.protocol import Turn
from harness.tools import build_tool_specs


FAKE_JPEG = b"\xff\xd8\xff\xe0TEST\xff\xd9"
SAMPLE_STATIC = {
    "backend": "mujoco",
    "robot": "x5",
    "scene": "template",
    "coordinate_frame": {"name": "world", "units": "m", "description": "右手世界坐标系"},
    "arms": {
        "left": {"dofs": 6, "opening_range_m": [0.0, 0.088], "workspace_min_m": [-0.55, -0.03, 0.77], "workspace_max_m": [0.55, 0.67, 1.25]},
        "right": {"dofs": 6, "opening_range_m": [0.0, 0.088], "workspace_min_m": [-0.55, -0.03, 0.77], "workspace_max_m": [0.55, 0.67, 1.25]},
    },
    "cameras": {"table_edge": {"role": "main"}, "left_wrist": {"role": "wrist"}},
    "default_camera": "table_edge",
    "capabilities": {"get_info": True, "locate": True},
}


def _provider(**overrides):
    return {
        **PROVIDER_DEFAULTS,
        "base_url": "https://api.example.com/v1",
        "api_key": "sk-secret-token-123",
        "model": "test-main",
        **overrides,
    }


def _tool_specs(*, supports_get_info=True, supports_wait=False, enabled_tools=None):
    return build_tool_specs(
        SAMPLE_STATIC,
        supports_get_info=supports_get_info,
        supports_wait=supports_wait,
        enabled_tools=enabled_tools,
    )


class GatewayAndContextTests(unittest.TestCase):
    def test_static_system_prompt_is_stable_and_injects_optional_tools_only_in_catalog(self):
        specs = _tool_specs(
            supports_get_info=True,
            supports_wait=True,
            enabled_tools={"get_info": True, "wait": True, "update_plan": True, "edit_skill": True},
        )
        sys_a = build_system_prompt(SAMPLE_STATIC, specs, full_context=True, action_mode="json")
        sys_b = build_system_prompt(SAMPLE_STATIC, specs, full_context=True, action_mode="json")
        self.assertEqual(sys_a, sys_b)
        self.assertIn("`get_info(", sys_a)
        self.assertIn("`wait(", sys_a)
        self.assertIn("`update_plan(", sys_a)
        self.assertIn("`edit_skill(", sys_a)
        self.assertNotIn("subtask_result", sys_a)
        self.assertNotIn("MuJoCo 仿真环境中操作机械臂", sys_a)
        # Do not leak scene name, robot name, backend name, snapshot_id, or removed sections.
        self.assertNotIn("mujoco", sys_a)
        self.assertNotIn("template", sys_a)
        self.assertNotIn('"x5"', sys_a)
        self.assertNotIn("snapshot_id", sys_a)
        self.assertNotIn("多臂协作", sys_a)
        self.assertNotIn("视角选择", sys_a)
        self.assertNotIn("规划与恢复", sys_a)
        self.assertNotIn("四舍五入", sys_a)
        self.assertIn("keep 4 decimal places", sys_a)
        self.assertIn("Arms: 2 total, IDs: left, right.", sys_a)
        self.assertIn("main camera `table_edge` (default global overview)", sys_a)
        self.assertIn("fixed to the gripper, looking toward the fingertips", sys_a)
        self.assertIn("## Tool Calling Rules", sys_a)
        self.assertIn("## Output Format", sys_a)
        self.assertNotIn("## 输出契约", sys_a)
        self.assertNotIn("## 输出格式硬约束", sys_a)
        # Optional tools must only appear inside their own ## Tool Catalog entry, never elsewhere.
        for tool_name in ("get_info", "wait", "update_plan", "edit_skill"):
            other_lines = [line for line in sys_a.splitlines() if not line.startswith(f"- `{tool_name}(")]
            self.assertNotIn(tool_name, "\n".join(other_lines))
        non_measure_lines = [line for line in sys_a.splitlines() if not line.startswith("- `measure(")]
        self.assertNotRegex("\n".join(non_measure_lines), r"\bmeasure\b")
        # Manipulation semantics: contact statuses, incremental tracking, and batch short-circuit rules
        self.assertIn("bilateral_contact", sys_a)
        self.assertIn("drive_target_opening_m", sys_a)
        self.assertIn("remaining_decisions", sys_a)
        self.assertIn("share a single frame snapshot", sys_a)
        self.assertNotIn("TCP Geometry", sys_a)  # SAMPLE_STATIC has no approach_axis_tcp / closing_axis_tcp
        self.assertNotIn("Camera Axes", sys_a)

        # TCP geometry + fingertip + camera direction notes appear when backend provides them,
        # and static_device folds common arm fields while preserving per-arm base_position_m.
        static_with_tcp = {
            **SAMPLE_STATIC,
            "arms": {
                arm: {
                    **meta,
                    "base_position_m": [-0.3, 0.0, 0.765] if arm == "left" else [0.3, 0.0, 0.765],
                    "approach_axis_tcp": [0, 0, 1],
                    "closing_axis_tcp": [-1, 0, 0],
                    "pad_centers_in_tcp_m": [[0.03, 0, 0], [-0.03, 0, 0]],
                    "fingertip_offset_along_approach_m": 0.0076,
                    "pad_thickness_m": 0.003,
                    "finger_outer_thickness_m": 0.0295,
                }
                for arm, meta in SAMPLE_STATIC["arms"].items()
            },
            "cameras": {
                "table_edge": {
                    "role": "main",
                    "image_right_dir": [1.0, 0.0, 0.0],
                    "image_down_dir": [0.0, -0.866, -0.5],
                    "view_forward_dir": [0.0, 0.5, -0.866],
                },
                "left_wrist": {
                    "role": "wrist",
                    "arm": "left",
                    "image_right_tcp": [-1.0, 0.0, 0.0],
                    "image_down_tcp": [0.0, -0.7071, -0.7071],
                    "view_forward_tcp": [0.0, -0.7071, 0.7071],
                },
            },
        }
        sys_tcp = build_system_prompt(static_with_tcp, specs, full_context=True, action_mode="json")
        self.assertIn("TCP Geometry", sys_tcp)
        self.assertIn("approach_axis_tcp", sys_tcp)
        self.assertIn("fingertip_offset_along_approach_m", sys_tcp)
        self.assertIn("finger_outer_thickness_m", sys_tcp)
        self.assertIn("Camera Axes", sys_tcp)
        self.assertIn('"arm_spec":', sys_tcp)
        self.assertIn('"base_position_m":[-0.3,0,0.765]', sys_tcp)
        self.assertIn('"base_position_m":[0.3,0,0.765]', sys_tcp)

    def test_prompt_matches_optional_tool_switches_without_leaks(self):
        # Default switches: get_info and wait are on (when supported), update_plan and edit_skill are off.
        default_specs = build_tool_specs(SAMPLE_STATIC, supports_get_info=True, supports_wait=True)
        self.assertEqual(set(default_specs), {"show", "locate", "move", "grip", "wait", "get_info"})
        self.assertEqual(default_specs["get_info"].schema["properties"]["scope"]["enum"], ["state"])
        prompt_default = build_system_prompt(SAMPLE_STATIC, default_specs, full_context=True, action_mode="json")
        self.assertIn("get_info", prompt_default)
        self.assertIn("wait", prompt_default)
        self.assertNotIn("update_plan", prompt_default)
        self.assertNotIn("edit_skill", prompt_default)

        # All optional tools off: only the 4 mandatory tools remain, skills stay read-only.
        minimal_specs = build_tool_specs(
            SAMPLE_STATIC,
            supports_get_info=True,
            supports_wait=True,
            enabled_tools={"get_info": False, "wait": False, "update_plan": False, "edit_skill": False},
        )
        self.assertEqual(set(minimal_specs), {"show", "locate", "move", "grip"})
        prompt_minimal = build_system_prompt(SAMPLE_STATIC, minimal_specs, full_context=True, action_mode="json")
        self.assertNotIn("get_info", prompt_minimal)
        self.assertNotIn("wait", prompt_minimal)
        self.assertNotIn("update_plan", prompt_minimal)
        self.assertNotIn("edit_skill", prompt_minimal)
        self.assertNotIn("skills_patch", prompt_minimal)
        self.assertIn("`skills`", prompt_minimal)

    def test_image_store_deduplicates_by_sha1(self):
        store = ImageStore()
        id1 = store.put(FAKE_JPEG)
        id2 = store.put(FAKE_JPEG)
        self.assertEqual(id1, id2)
        self.assertEqual(len(store), 1)
        self.assertTrue(store.data_url(id1).startswith("data:image/jpeg;base64,"))

    def test_state_changed_handles_angle_wraparound(self):
        prev = {"tcp": {"position_m": [0.0, 0.0, 0.9], "euler_deg": [179.96, 0.0, 0.0]}, "opening_m": 0.05, "contact": "no_contact"}
        curr = {"tcp": {"position_m": [0.0, 0.0, 0.9], "euler_deg": [-179.96, 0.0, 0.0]}, "opening_m": 0.05, "contact": "no_contact"}
        self.assertFalse(state_changed(prev, curr))
        curr_moved = {"tcp": {"position_m": [0.0, 0.0, 0.902], "euler_deg": [-179.96, 0.0, 0.0]}, "opening_m": 0.05, "contact": "no_contact"}
        self.assertTrue(state_changed(prev, curr_moved))

    def test_chat_completions_full_mode_commits_replays_reasoning_and_uses_flat_batch_id(self):
        sent_bodies = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent_bodies.append(json.loads(request.content.decode("utf-8")))
            if len(sent_bodies) == 1:
                content = json.dumps({"tools": [{"steps": 0, "name": "show", "arguments": {}}]})
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content, "reasoning_content": "thought-1"}}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                    },
                )
            content = json.dumps({"status": "completed"})
            return httpx.Response(
                200,
                json={"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}]},
            )

        gw = ModelGateway(_provider(prompt_cache_key="auto"), context_mode="full", action_mode="json")
        transport = httpx.MockTransport(handler)
        client = httpx.Client(transport=transport)
        tools = _tool_specs()
        try:
            with patch.object(gw, "_client", return_value=client):
                ctx = {
                    "task_id": "task-1",
                    "task": "拿起方块",
                    "static_info": SAMPLE_STATIC,
                    "state": {"arms": {"left": {"tcp": {"position_m": [0, 0, 1], "euler_deg": [0, 0, 0]}, "opening_m": 0.08, "contact": "no_contact"}}},
                    "images": (FAKE_JPEG,),
                    "plan": [],
                    "turns": [],
                    "errors": [],
                    "skills": {"tip-a": "hello"},
                    "context_store": ContextStore(),
                }
                pending = gw.decide(ctx, tools)
                while (reply := pending.poll()) is None:
                    pass
                gw.release()
                self.assertEqual(reply.value.batch.batch_id, 1)
                self.assertEqual(reply.thinking, "thought-1")
                ctx["turns"].append(
                    Turn(
                        reply.value.batch,
                        {"status": "ok", "feedback": [{"call_id": 1, "step": 0, "name": "show", "status": "ok"}]},
                        (FAKE_JPEG,),
                        (1,),
                    )
                )
                ctx["skills"]["tip-b"] = "new tip"
                pending2 = gw.decide(ctx, tools)
                while (reply2 := pending2.poll()) is None:
                    pass
                gw.release()
                self.assertEqual(reply2.value.finish, {"status": "completed"})

            # Verify system prompt identical, reasoning replayed, state popped after round 1, and flat batch_id sent.
            self.assertEqual(sent_bodies[0]["messages"][0]["content"], sent_bodies[1]["messages"][0]["content"])
            self.assertEqual(sent_bodies[1]["messages"][2]["reasoning_content"], "thought-1")
            round2_user = json.loads(sent_bodies[1]["messages"][-1]["content"][0]["text"])
            self.assertEqual(round2_user["batch_id"], 1)
            self.assertNotIn("call_id", round2_user)
            self.assertNotIn("phase", round2_user)
            self.assertNotIn("state", round2_user)
            self.assertEqual(round2_user["skills_patch"], {"upsert": {"tip-b": "new tip"}})
            self.assertEqual(sent_bodies[0]["prompt_cache_key"], "main:mujoco:template:x5")
        finally:
            client.close()
            gw.close()

    def test_dynamic_mode_deduplicates_show_with_flat_call_ids(self):
        gw = ModelGateway(_provider(), context_mode="dynamic", action_mode="json")
        tools = _tool_specs()
        try:
            ctx = {
                "task_id": "task-1",
                "task": "连续观测",
                "static_info": SAMPLE_STATIC,
                "plan": [],
                "turns": [
                    Turn(
                        ToolBatch(1, [{"steps": 0, "name": "show", "arguments": {}}]),
                        {"status": "ok", "feedback": [{"call_id": 1, "step": 0, "name": "show", "status": "ok"}]},
                        (FAKE_JPEG,),
                        (1,),
                    ),
                    Turn(
                        ToolBatch(2, [{"steps": 0, "name": "show", "arguments": {}}]),
                        {"status": "ok", "feedback": [{"call_id": 2, "step": 0, "name": "show", "status": "ok"}]},
                        (FAKE_JPEG,),
                        (2,),
                    ),
                ],
                "errors": [],
                "context_store": ContextStore(),
            }
            body = gw.build_main(ctx, tools)
            user_texts = [
                m["content"][0]["text"]
                for m in body["messages"]
                if m["role"] == "user"
            ]
            # First turn's show was deduplicated; only batch 2 receipt remains
            self.assertEqual(len(user_texts), 2)
            receipt = json.loads(user_texts[1])
            self.assertEqual(receipt["batch_id"], 2)
            self.assertEqual(receipt["result"]["feedback"][0]["call_id"], 2)
        finally:
            gw.close()

    def test_verdict_completed_needs_no_message_but_failed_requires_message(self):
        gw = ModelGateway(_provider(), context_mode="full", action_mode="json")
        try:
            ok = gw._parse(
                {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": '{"status":"completed"}'}}]},
                1,
            )
            self.assertEqual(ok.finish, {"status": "completed"})

            failed = gw._parse(
                {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": '{"status":"failed","message":"IK 无解"}'}}]},
                2,
            )
            self.assertEqual(failed.finish, {"status": "failed", "message": "IK 无解"})

            with self.assertRaises(ValueError):
                gw._parse(
                    {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": '{"status":"failed"}'}}]},
                    3,
                )
        finally:
            gw.close()

    def test_extract_thinking_handles_plaintext_fields_and_skips_encrypted(self):
        self.assertEqual(
            extract_thinking({"choices": [{"message": {"reasoning_content": "先观察桌面"}}]}),
            "先观察桌面",
        )
        self.assertEqual(
            extract_thinking(
                {
                    "choices": [
                        {
                            "message": {
                                "reasoning": "复用思考",
                                "reasoning_details": [
                                    {"type": "reasoning.text", "text": "复用思考", "signature": "sig"},
                                    {"type": "reasoning.summary", "summary": "补充摘要"},
                                    {"type": "reasoning.encrypted", "data": "CIPHERTEXT"},
                                ],
                            }
                        }
                    ]
                }
            ),
            "复用思考\n补充摘要",
        )
        self.assertEqual(
            extract_thinking({"choices": [{"message": {"thinking": {"thinking": "检查可达性", "signature": "s"}}}]}),
            "检查可达性",
        )
        self.assertEqual(
            extract_thinking({"choices": [{"message": {"content": "<think>内嵌思考</think>{\"status\":\"completed\"}"}}]}),
            "内嵌思考",
        )
        self.assertEqual(
            extract_thinking(
                {
                    "output": [
                        {
                            "type": "reasoning",
                            "encrypted_content": "ENC",
                            "summary": [{"type": "summary_text", "text": "响应摘要"}],
                        }
                    ]
                },
                uses_responses=True,
            ),
            "响应摘要",
        )
        self.assertEqual(
            extract_thinking({"output": [{"type": "reasoning", "encrypted_content": "ENC", "summary": []}]}, uses_responses=True),
            "",
        )
        self.assertEqual(
            extract_thinking({"choices": [{"message": {"reasoning_content": "**Locating the red bowl****Locating the red bowl**"}}]}),
            "Locating the red bowl",
        )
        self.assertEqual(
            extract_thinking(
                {"choices": [{"message": {"reasoning_content": "**Step 1****Step 2**\n\n计算 0.05 * 2 后调用 **move**"}}]}
            ),
            "Step 1\nStep 2\n计算 0.05 * 2 后调用 move",
        )

    def test_responses_wire_api_and_secret_redaction_on_http_error(self):
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": {"message": "bad key sk-secret-token-123"}})

        gw = ModelGateway(_provider(wire_api="responses"), context_mode="full", action_mode="json")
        client = httpx.Client(transport=httpx.MockTransport(handler))
        tools = _tool_specs()
        try:
            with patch.object(gw, "_client", return_value=client):
                ctx = {
                    "task_id": "task-1",
                    "task": "测试",
                    "static_info": SAMPLE_STATIC,
                    "plan": [],
                    "turns": [],
                    "errors": [],
                    "context_store": ContextStore(),
                }
                pending = gw.decide(ctx, tools)
                with self.assertRaises(GatewayError) as raised:
                    while True:
                        if pending.poll() is not None:
                            break
                self.assertNotIn("sk-secret-token-123", str(raised.exception))
                self.assertIn("[REDACTED]", str(raised.exception))
        finally:
            client.close()
            gw.close()

    def test_validate_provider_supports_anthropic_and_gemini(self):
        validate_provider(
            _provider(
                base_url="https://api.anthropic.com",
                model="claude-opus-5-5",
                wire_api="anthropic",
                temperature=1.0,
            )
        )
        validate_provider(
            _provider(
                base_url="https://generativelanguage.googleapis.com/v1beta",
                model="gemini-2.5-pro",
                wire_api="gemini",
                temperature=1.5,
            )
        )
        with self.assertRaisesRegex(ValueError, "temperature"):
            validate_provider(_provider(wire_api="anthropic", temperature=1.2))
        with self.assertRaisesRegex(ValueError, "wire_api"):
            validate_provider(_provider(wire_api="unknown_api"))

    def test_anthropic_full_mode_caches_prefix_replays_thinking_and_handles_retry_and_refusal(self):
        sent_requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent_requests.append((str(request.url), dict(request.headers), json.loads(request.content.decode("utf-8"))))
            call_no = len(sent_requests)
            if call_no == 1:
                return httpx.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
            if call_no == 2:
                return httpx.Response(
                    200,
                    headers={"request-id": "req_ant_01"},
                    json={
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "stop_reason": "end_turn",
                        "content": [
                            {"type": "thinking", "thinking": "先看一眼桌面", "signature": "sig-round-1"},
                            {"type": "redacted_thinking", "data": "ENCRYPTED_BLOB"},
                            {"type": "text", "text": json.dumps({"tools": [{"steps": 0, "name": "show", "arguments": {}}]})},
                        ],
                        "usage": {
                            "input_tokens": 200,
                            "cache_creation_input_tokens": 800,
                            "cache_read_input_tokens": 1000,
                            "output_tokens": 55,
                        },
                    },
                )
            if call_no == 3:
                # Trigger InvalidModelJSON recovery once
                return httpx.Response(
                    200,
                    json={
                        "id": "msg_2_bad",
                        "type": "message",
                        "role": "assistant",
                        "stop_reason": "end_turn",
                        "content": [{"type": "text", "text": "not valid json"}],
                    },
                )
            return httpx.Response(
                200,
                headers={"request-id": "req_ant_02"},
                json={
                    "id": "msg_2",
                    "type": "message",
                    "role": "assistant",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": json.dumps({"status": "completed"})}],
                    "usage": {"input_tokens": 50, "cache_read_input_tokens": 1900, "output_tokens": 12},
                },
            )

        gw = ModelGateway(
            _provider(
                base_url="https://api.anthropic.com",
                api_key="sk-ant-secret",
                model="claude-opus-5-5",
                wire_api="anthropic",
                response_mode="json_schema",
                reasoning_effort="high",
                output_tokens=16000,
                max_transport_retries=1,
            ),
            context_mode="full",
            action_mode="json",
        )
        client = httpx.Client(transport=httpx.MockTransport(handler))
        tools = _tool_specs()
        try:
            with patch.object(gw, "_client", return_value=client):
                ctx = {
                    "task_id": "task-ant",
                    "task": "观察桌面",
                    "static_info": SAMPLE_STATIC,
                    "images": (FAKE_JPEG,),
                    "plan": [],
                    "turns": [],
                    "errors": [],
                    "context_store": ContextStore(),
                }
                pending = gw.decide(ctx, tools)
                while (reply := pending.poll()) is None:
                    pass
                gw.release()
                self.assertEqual(reply.request_id, "req_ant_01")
                self.assertEqual(reply.thinking, "先看一眼桌面")
                self.assertEqual(
                    input_token_usage(reply.usage),
                    {"input_tokens": 2000, "cached_tokens": 1000, "output_tokens": 55},
                )

                ctx["turns"].append(
                    Turn(
                        reply.value.batch,
                        {"status": "ok", "feedback": [{"call_id": 1, "step": 0, "name": "show", "status": "ok"}]},
                        (FAKE_JPEG,),
                        (1,),
                    )
                )
                pending2 = gw.decide(ctx, tools)
                while (reply2 := pending2.poll()) is None:
                    pass
                gw.release()
                self.assertEqual(reply2.value.finish, {"status": "completed"})

            # Endpoint normalized from https://api.anthropic.com -> /v1/messages and proper auth headers used
            url1, headers1, body1 = sent_requests[1]
            self.assertEqual(url1, "https://api.anthropic.com/v1/messages")
            self.assertEqual(headers1["x-api-key"], "sk-ant-secret")
            self.assertEqual(headers1["anthropic-version"], ANTHROPIC_VERSION)
            self.assertNotIn("authorization", headers1)
            self.assertNotIn("prompt_cache_key", body1)
            self.assertEqual(body1["thinking"], {"type": "adaptive", "display": "summarized"})
            self.assertEqual(body1["output_config"]["effort"], "high")
            self.assertEqual(body1["output_config"]["format"]["type"], "json_schema")
            self.assertEqual(body1["system"][0]["cache_control"], {"type": "ephemeral"})
            # Round 1 image uses Anthropic base64 source block and has trailing cache_control
            self.assertEqual(body1["messages"][0]["content"][1]["type"], "image")
            self.assertEqual(body1["messages"][0]["content"][1]["source"]["type"], "base64")
            self.assertEqual(body1["messages"][0]["content"][1]["source"]["media_type"], "image/jpeg")
            self.assertEqual(body1["messages"][0]["content"][1]["cache_control"], {"type": "ephemeral"})

            # Round 2 replays assistant thinking+signature untouched, and Round 1 stored message has NO stale cache_control
            _, _, body2 = sent_requests[2]
            self.assertNotIn("cache_control", body2["messages"][0]["content"][1])
            self.assertEqual(body2["messages"][1]["role"], "assistant")
            self.assertEqual(body2["messages"][1]["content"][0]["signature"], "sig-round-1")
            self.assertEqual(body2["messages"][1]["content"][1]["type"], "redacted_thinking")
            self.assertEqual(body2["messages"][2]["content"][-1]["cache_control"], {"type": "ephemeral"})

            # InvalidModelJSON correction retry appended cleanly, and final committed history excludes malformed reply
            _, _, body2_retry = sent_requests[3]
            self.assertEqual(len(body2_retry["messages"]), 5)
            self.assertEqual(len(ctx["context_store"].messages), 4)

            # Base URL ending with /v1 does not double-prefix /v1
            gw_v1 = ModelGateway(_provider(base_url="https://api.anthropic.com/v1", wire_api="anthropic"), action_mode="json")
            self.assertEqual(gw_v1._endpoint_url(), "https://api.anthropic.com/v1/messages")
            gw_v1.close()

            # Refusal raises non-retryable GatewayError
            with self.assertRaisesRegex(GatewayError, "模型拒绝了请求"):
                gw._parse({"stop_reason": "refusal", "stop_details": {"category": "cyber"}, "content": []}, 9)
        finally:
            client.close()
            gw.close()

    def test_gemini_full_and_dynamic_modes_thinking_replay_urls_and_refusal(self):
        sent_requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent_requests.append((str(request.url), dict(request.headers), json.loads(request.content.decode("utf-8"))))
            if len(sent_requests) == 1:
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {
                                "finishReason": "STOP",
                                "content": {
                                    "role": "model",
                                    "parts": [
                                        {"text": "检查相机画面", "thought": True},
                                        {
                                            "text": json.dumps({"tools": [{"steps": 0, "name": "show", "arguments": {}}]}),
                                            "thoughtSignature": "gem-sig-1",
                                        },
                                    ],
                                },
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 1200,
                            "cachedContentTokenCount": 400,
                            "candidatesTokenCount": 60,
                            "thoughtsTokenCount": 140,
                            "totalTokenCount": 1400,
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "role": "model",
                                "parts": [{"text": json.dumps({"status": "completed"})}],
                            },
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 1500,
                        "cachedContentTokenCount": 1100,
                        "candidatesTokenCount": 15,
                        "totalTokenCount": 1515,
                    },
                },
            )

        gw = ModelGateway(
            _provider(
                base_url="https://generativelanguage.googleapis.com",
                api_key="AIza-secret-key",
                model="models/gemini-2.5-pro",
                wire_api="gemini",
                response_mode="json_schema",
                reasoning_effort="high",
                output_tokens=8192,
            ),
            context_mode="full",
            action_mode="json",
        )
        client = httpx.Client(transport=httpx.MockTransport(handler))
        tools = _tool_specs()
        try:
            with patch.object(gw, "_client", return_value=client):
                ctx = {
                    "task_id": "task-gem",
                    "task": "观察桌面",
                    "static_info": SAMPLE_STATIC,
                    "images": (FAKE_JPEG,),
                    "plan": [],
                    "turns": [],
                    "errors": [],
                    "context_store": ContextStore(),
                }
                pending = gw.decide(ctx, tools)
                while (reply := pending.poll()) is None:
                    pass
                gw.release()
                self.assertEqual(reply.thinking, "检查相机画面")
                self.assertEqual(
                    input_token_usage(reply.usage),
                    {"input_tokens": 1200, "cached_tokens": 400, "output_tokens": 200, "total_tokens": 1400},
                )

                ctx["turns"].append(
                    Turn(
                        reply.value.batch,
                        {"status": "ok", "feedback": [{"call_id": 1, "step": 0, "name": "show", "status": "ok"}]},
                        (FAKE_JPEG,),
                        (1,),
                    )
                )
                pending2 = gw.decide(ctx, tools)
                while (reply2 := pending2.poll()) is None:
                    pass
                gw.release()
                self.assertEqual(reply2.value.finish, {"status": "completed"})

            url1, headers1, body1 = sent_requests[0]
            self.assertEqual(
                url1,
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent",
            )
            self.assertEqual(headers1["x-goog-api-key"], "AIza-secret-key")
            self.assertNotIn("AIza-secret-key", url1)
            self.assertNotIn("model", body1)
            self.assertNotIn("prompt_cache_key", body1)
            self.assertIn("parts", body1["systemInstruction"])
            self.assertEqual(body1["generationConfig"]["maxOutputTokens"], 8192)
            self.assertEqual(body1["generationConfig"]["responseMimeType"], "application/json")
            self.assertIn("responseJsonSchema", body1["generationConfig"])
            self.assertEqual(
                body1["generationConfig"]["thinkingConfig"],
                {"includeThoughts": True, "thinkingBudget": 16384},
            )
            self.assertEqual(body1["contents"][0]["parts"][1]["inlineData"]["mimeType"], "image/jpeg")

            # Round 2 replays model role with thoughtSignature intact
            _, _, body2 = sent_requests[1]
            self.assertEqual(body2["contents"][1]["role"], "model")
            self.assertEqual(body2["contents"][1]["parts"][1]["thoughtSignature"], "gem-sig-1")

            # Gemini 3 uses thinkingLevel instead of thinkingBudget, and dynamic mode uses role="model"
            gw3 = ModelGateway(
                _provider(
                    base_url="https://generativelanguage.googleapis.com/v1beta",
                    model="gemini-3-pro",
                    wire_api="gemini",
                    response_mode="json_object",
                    reasoning_effort="medium",
                ),
                context_mode="dynamic",
                action_mode="json",
            )
            try:
                dyn_ctx = {
                    "task_id": "task-gem-dyn",
                    "task": "连续观测",
                    "static_info": SAMPLE_STATIC,
                    "plan": [],
                    "turns": [
                        Turn(
                            ToolBatch(1, [{"steps": 0, "name": "show", "arguments": {}}]),
                            {"status": "ok", "feedback": [{"call_id": 1, "step": 0, "name": "show", "status": "ok"}]},
                            (FAKE_JPEG,),
                            (1,),
                        )
                    ],
                    "errors": [],
                    "context_store": ContextStore(),
                }
                dyn_body = gw3.build_main(dyn_ctx, tools)
                self.assertEqual(
                    dyn_body["generationConfig"]["thinkingConfig"],
                    {"includeThoughts": True, "thinkingLevel": "MEDIUM"},
                )
                self.assertEqual(dyn_body["generationConfig"]["responseMimeType"], "application/json")
                self.assertNotIn("responseJsonSchema", dyn_body["generationConfig"])
                self.assertEqual([c["role"] for c in dyn_body["contents"]], ["user", "model", "user"])
            finally:
                gw3.close()

            # Safety / promptFeedback refusal raises GatewayError
            with self.assertRaisesRegex(GatewayError, "SAFETY"):
                gw._parse({"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]}, 9)
            with self.assertRaisesRegex(GatewayError, "PROHIBITED_CONTENT"):
                gw._parse({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}, 10)
        finally:
            client.close()
            gw.close()

    def test_extract_thinking_supports_anthropic_and_gemini(self):
        self.assertEqual(
            extract_thinking(
                {
                    "content": [
                        {"type": "thinking", "thinking": "分析夹爪可达性", "signature": "sig"},
                        {"type": "redacted_thinking", "data": "SECRET"},
                        {"type": "text", "text": '{"status":"completed"}'},
                    ]
                },
                wire_api="anthropic",
            ),
            "分析夹爪可达性",
        )
        self.assertEqual(
            extract_thinking(
                {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"text": "先定位红色方块", "thought": True},
                                    {"text": '{"status":"completed"}'},
                                ],
                            }
                        }
                    ]
                },
                wire_api="gemini",
            ),
            "先定位红色方块",
        )

    def test_responses_requests_reasoning_summary_and_reasoning_token_count(self):
        gw = ModelGateway(_provider(wire_api="responses", reasoning_effort="medium"), context_mode="full", action_mode="json")
        try:
            ctx = {
                "task_id": "task-r",
                "task": "观察桌面",
                "static_info": SAMPLE_STATIC,
                "plan": [],
                "turns": [],
                "errors": [],
                "context_store": ContextStore(),
            }
            body = gw.build_main(ctx, _tool_specs())
            self.assertEqual(body["reasoning"], {"effort": "medium", "summary": "auto"})
        finally:
            gw.close()

        self.assertEqual(
            reasoning_token_count({"completion_tokens_details": {"reasoning_tokens": 131}}),
            131,
        )
        self.assertEqual(
            reasoning_token_count({"output_tokens_details": {"reasoning_tokens": 184}}),
            184,
        )
        self.assertEqual(
            reasoning_token_count({"thoughtsTokenCount": 92}),
            92,
        )
        self.assertEqual(reasoning_token_count({}), 0)


if __name__ == "__main__":
    unittest.main()
