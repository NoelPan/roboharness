"""Sequential model turns and bridge-driven keep-alive waits."""

from dataclasses import replace
import time

from bridge.protocol import ToolBatch, round_positions

from .code_runner import CodeRunner
from .config import DEFAULT_ACTION_MODE
from .context import ContextStore
from .events import input_token_usage, reasoning_token_count
from .gateway import GatewayError
from .protocol import Turn


def await_reply(gateway, pending, bridge, events, task_id):
    fields = {"task_id": task_id, "batch_id": pending.batch_id, "role": pending.role, "model": pending.model}
    usage = {}
    try:
        events.emit("model_request", **fields, usage=usage)
        while True:
            bridge.check_abort()
            if pending is not gateway.pending or pending.task_id != task_id:
                raise GatewayError("模型响应已取消")
            if time.monotonic() >= pending.deadline:
                raise GatewayError("模型请求超时")
            reply = pending.poll()
            if reply is not None:
                raw_usage = getattr(reply, "usage", None)
                usage.update(input_token_usage(raw_usage))
                events.record_usage(usage)
                if thinking := getattr(reply, "thinking", ""):
                    events.thinking(thinking)
                elif getattr(events, "debug", False) and (r_tokens := reasoning_token_count(raw_usage)):
                    events.debug_line(
                        f"[DEBUG] 思考 · 模型消耗了 {r_tokens} reasoning_tokens，但接口未返回明文思考内容"
                    )
                return reply.value
            events.model_wait(pending.role)
            bridge.idle_tick(0.02)
    finally:
        gateway.release()
        events.clear_status()


def task_context(static_info, task_id, task, *, initial_state=None):
    ctx = {
        "task_id": task_id,
        "task": task,
        "static_info": round_positions(static_info or {}),
        "plan": [],
        "turns": [],
        "errors": [],
        "context_store": ContextStore(),
    }
    if initial_state is not None:
        ctx["state"] = round_positions(initial_state)
    return ctx


class AgentLoop:
    def __init__(
        self,
        gateway,
        dispatcher,
        task_id,
        task,
        *,
        static_info,
        max_decisions,
        tool_specs,
        initial_state=None,
        take_guidance=None,
        action_mode=DEFAULT_ACTION_MODE,
    ):
        self.gateway = gateway
        self.dispatcher = dispatcher
        self.bridge = dispatcher.bridge
        self.max_decisions = max_decisions
        self.tool_specs = tool_specs
        self.take_guidance = take_guidance
        self.action_mode = action_mode
        self.code_runner = CodeRunner(dispatcher, static_info) if action_mode == "tool_calling" else None
        self.context = task_context(static_info, task_id, task, initial_state=initial_state)
        self.rounds = 0
        self.dispatcher.events.task_progress(self.context)

    def collect_guidance(self):
        guidance = self.take_guidance() if self.take_guidance is not None else ()
        if guidance:
            self.context.setdefault("user_guidance", []).extend(guidance)
            for message in guidance:
                self.dispatcher.events.line(f"引导 · {message}", kind="user")
        return bool(guidance)

    def _record_discarded_tool_turn(self, batch_id, decision, reason: str):
        self.context["turns"].append(
            Turn(
                ToolBatch(batch_id, []),
                {
                    "status": "discarded",
                    "reason": reason,
                    "message": "Tool call was not executed because new user guidance or warnings arrived",
                },
                (),
                (),
                code=decision.code,
                tool_call=decision.tool_call,
            )
        )

    def step(self):
        gateway, tools, context = self.gateway, self.dispatcher, self.context
        self.bridge.check_abort()
        self.note_warnings()
        if self.rounds == 0:
            initial_images = tools.capture_main_view(context["task_id"])
            context["images"] = initial_images
            if initial_images:
                context["initial_images"] = initial_images
            fetched_state = tools.fetch_state(context["task_id"])
            if fetched_state is not None:
                rounded_state = round_positions(fetched_state)
                context["state"] = rounded_state
                context["initial_state"] = rounded_state
            elif tools.can_fetch_state:
                context.pop("state", None)
                context.pop("initial_state", None)
            elif "state" in context:
                context["initial_state"] = context["state"]
            self.note_warnings()
        self.collect_guidance()
        self.rounds += 1
        context["remaining_decisions"] = self.max_decisions - self.rounds
        try:
            sent_guidance = len(context.get("user_guidance", ()))
            pending = gateway.decide(context, self.tool_specs)
            decision = await_reply(gateway, pending, self.bridge, tools.events, context["task_id"])
            context.pop("state", None)
            context.pop("force_state", None)
            context.pop("images", None)
            context["sent_guidance"] = max(context.get("sent_guidance", 0), sent_guidance)
            context.pop("discarded_decision", None)
            self.bridge.check_abort()
            if self.collect_guidance():
                context["discarded_decision"] = pending.batch_id
                if self.action_mode == "tool_calling" and decision.tool_call is not None:
                    self._record_discarded_tool_turn(pending.batch_id, decision, "user_guidance")
                return None
            if self.note_warnings():
                context["discarded_decision"] = pending.batch_id
                if self.action_mode == "tool_calling" and decision.tool_call is not None:
                    self._record_discarded_tool_turn(pending.batch_id, decision, "warnings")
                    _at, err = context["errors"][-1]
                    context["errors"][-1] = (len(context["turns"]), err)
                return None
            return self.apply_decision(decision, pending.batch_id)
        except GatewayError as exc:
            if not getattr(exc, "retry_decision", False):
                raise
            tools.events.warn("model_response", f"第 {self.rounds} 轮回执 · {exc}")
            context["errors"].append((len(context["turns"]), str(exc)))
            return None

    def apply_decision(self, decision, batch_id):
        tools, context = self.dispatcher, self.context
        if decision.finish is not None:
            return decision.finish
        if self.action_mode == "tool_calling":
            code = decision.code
            if not code:
                raise GatewayError("Reply must contain an executable Python code block", retry_decision=True)
            before_step = self.collect_guidance if self.take_guidance is not None else None
            outcome = self.code_runner.execute_cell(code, batch_id, context, before_step=before_step)
            self.bridge.check_abort()
            recorded_batch = ToolBatch(batch_id, round_positions(outcome.executed_tools))
            context["turns"].append(
                Turn(
                    recorded_batch,
                    round_positions(outcome.result),
                    outcome.images,
                    outcome.call_ids,
                    code=code,
                    tool_call=decision.tool_call,
                    image_call_ids=outcome.image_call_ids,
                )
            )
            if (outcome.result or {}).get("warnings"):
                self._refresh_state_after_warning()
            return outcome.finish
        batch = decision.batch
        if batch is None:
            raise GatewayError("Reply must contain tool calls or a task verdict", retry_decision=True)
        if batch.batch_id != batch_id:
            raise GatewayError("Tool batch does not belong to the current model request", retry_decision=True)
        before_step = self.collect_guidance if self.take_guidance is not None else None
        result, images = tools.dispatch_batch(batch, context, before_step=before_step)
        self.bridge.check_abort()
        recorded_batch = replace(batch, tools=round_positions(batch.tools))
        context["turns"].append(
            Turn(
                recorded_batch,
                round_positions(result),
                images,
                tools.last_batch_call_ids,
                image_call_ids=tools.last_batch_image_call_ids,
            )
        )
        if (result or {}).get("warnings"):
            self._refresh_state_after_warning()
        return None

    def _refresh_state_after_warning(self):
        refreshed = self.dispatcher.fetch_state(self.context["task_id"])
        if refreshed is not None:
            self.context["state"] = round_positions(refreshed)
            self.context["force_state"] = True

    def note_warnings(self):
        warnings = self.dispatcher.take_warnings()
        if warnings:
            self.context["errors"].append((len(self.context["turns"]), {"warnings": warnings}))
            self._refresh_state_after_warning()
        return bool(warnings)
