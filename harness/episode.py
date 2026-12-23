"""Backend-agnostic harness orchestrating single and persistent tasks via a RobotBridge."""

from __future__ import annotations

from pathlib import Path
import time

from bridge.base import RobotBridge
from bridge.protocol import (
    BridgeControlFault,
    BridgeTaskTimeout,
    BridgeUserStop,
    ToolBatch,
    ToolCall,
    round_positions,
)

from .code_runner import CodeRunner
from .config import DEFAULT_ACTION_MODE
from .gateway import GatewayError
from .loop import AgentLoop, await_reply, task_context
from .protocol import Turn
from .tools import HarnessToolSuite


class Harness:
    def __init__(
        self,
        bridge: RobotBridge,
        gateway,
        config: dict,
        events,
        *,
        skills_dir: Path | None = None,
        debug: bool | None = None,
        debug_dir: Path | None = None,
        action_mode: str | None = None,
    ):
        self.bridge = bridge
        self.gateway = gateway
        self.config = config
        self.events = events
        self.debug = bool(getattr(events, "debug", False)) if debug is None else bool(debug)
        self.action_mode = (
            action_mode
            or getattr(gateway, "action_mode", None)
            or (config.get("runtime") or {}).get("action_mode")
            or DEFAULT_ACTION_MODE
        )

        self.static_info: dict = {}
        self.initial_state: dict | None = None
        if bridge.supports_get_info:
            info_result = bridge.get_info("all")
            if info_result.payload.get("status") == "ok":
                self.static_info = info_result.payload.get("static") or {}
                self.initial_state = info_result.payload.get("state")

        self.tool_suite = HarnessToolSuite(
            bridge,
            events,
            static_info=self.static_info,
            full_feedback=getattr(gateway, "full_context", False),
            tool_switches=config.get("tools"),
            skills_dir=skills_dir,
            debug=self.debug,
            debug_dir=debug_dir,
        )
        self.tool_specs = self.tool_suite.specs
        self.task_number = 0

    def run_task(self, task: str, *, take_guidance=None) -> dict:
        self.task_number += 1
        task_id = f"task-{self.task_number}"
        bridge = self.bridge
        started = time.monotonic()
        deadline_s = self.config["runtime"]["task_deadline_s"]
        bridge.begin_task(task_id, task, deadline_s=deadline_s)
        self.events.begin(task_id, task)
        dispatcher, loop, finish = None, None, None
        status, reason, paused = "failed", "已达到主模型轮数上限", False
        stop_info: dict = {}
        finished_at = None
        try:
            dispatcher = self.tool_suite.for_task(task_id)
            loop = AgentLoop(
                self.gateway,
                dispatcher,
                task_id,
                task,
                static_info=self.static_info,
                max_decisions=self.config["runtime"]["max_decisions"],
                tool_specs=self.tool_specs,
                initial_state=self.initial_state if self.task_number == 1 else None,
                take_guidance=take_guidance,
                action_mode=self.action_mode,
            )
            loop.context["skills"] = self.tool_suite.load_skills()
            for _ in range(self.config["runtime"]["max_decisions"]):
                finish = loop.step()
                if finish is not None:
                    finished_at = time.monotonic()
                    status, reason = finish["status"], finish.get("message", "")
                    break
        except (BridgeUserStop, KeyboardInterrupt, BridgeTaskTimeout, GatewayError, BridgeControlFault) as exc:
            finished_at = time.monotonic()
            reason = str(exc) or "用户中断"
            if isinstance(exc, (BridgeUserStop, KeyboardInterrupt)):
                status = "stopped"
            elif isinstance(exc, BridgeTaskTimeout):
                status = "timeout"
            if not isinstance(exc, GatewayError) and (dispatcher is None or not dispatcher.emergency_stopped):
                stop_info = bridge.emergency_stop(reason) or {}
                if dispatcher is not None:
                    dispatcher.emergency_stopped = True
            paused = isinstance(exc, BridgeControlFault)
        finally:
            if finished_at is None:
                finished_at = time.monotonic()
            self.gateway.release()

        elapsed_s = max(0.0, finished_at - started)
        duration_s = int(round(elapsed_s))

        if loop is not None:
            for message in loop.context.get("user_guidance", ())[loop.context.get("sent_guidance", 0):]:
                self.events.line(f"任务已结束，引导未送达 · {message}", kind="user")

        end_info = bridge.end_task(task_id) or {}
        evaluation = end_info.get("evaluation") or {"truth_success": None}
        if status == "completed" and evaluation.get("truth_success") is False:
            status, reason = "failed", "总任务物理评估未通过"

        metrics = end_info.get("metrics") or {}
        final_state = end_info.get("state")
        if final_state is None and dispatcher is not None:
            final_state = dispatcher.fetch_state(task_id)

        result = {
            "task_id": task_id,
            "action_mode": self.action_mode,
            "status": status,
            "reason": reason,
            "model": finish,
            "success": status == "completed",
            "requires_restart": paused,
            "exit_session": status == "stopped",
            "tool_calls": dispatcher.calls if dispatcher else 0,
            "actions_executed": dispatcher.actions if dispatcher else 0,
            "model_rounds": loop.rounds if loop else 0,
            "elapsed_s": elapsed_s,
            "duration_s": duration_s,
            "evaluation": round_positions(evaluation),
            "state": round_positions(final_state) if final_state is not None else None,
            "metrics": round_positions(metrics),
            "model_requests": tuple(self.events.requests),
            "plan": tuple(loop.context["plan"]) if loop else (),
        }
        held = end_info.get("held") or stop_info.get("held") or ()
        if paused or (status == "stopped" and held):
            held_text = ", ".join(held) if held else "无"
            self.events.line(f"后端已暂停 · 夹持 {held_text} · {reason}")
        self.events.finish(result)
        return result

    def check_api(self) -> dict:
        task_id = "api-check"
        bridge, gateway = self.bridge, self.gateway
        self.events.begin(task_id, "主模型与后端连通性自检")
        bridge.begin_task(task_id, "API 自检", deadline_s=self.config["runtime"]["task_deadline_s"])
        dispatcher = self.tool_suite.for_task(task_id)
        default_camera = self.tool_suite.default_camera
        cam_arg = f'camera="{default_camera}"' if default_camera else ""
        if self.action_mode == "tool_calling":
            task = (
                f'API self-check. On turn 1, call the native tool run_python with code that only calls robo.show({cam_arg}). '
                f'After receiving the real receipt and image, call the native tool finish(status="completed") on the next turn.'
            )
        else:
            task = f"API self-check. On turn 1, only call show({cam_arg}). After receiving the real tool receipt and image, finish with completed."
        context = task_context(self.static_info, task_id, task, initial_state=self.initial_state)
        context["skills"] = self.tool_suite.load_skills()
        passed: dict[str, bool] = {}
        try:
            initial_show = bridge.show(default_camera, task_id=task_id)
            if initial_show.payload.get("status") != "ok" or not initial_show.images:
                raise BridgeControlFault(initial_show.payload.get("message", "后端 show 未返回图像"))
            passed["backend_show"] = True
            self.events.line("后端 show · 通过")
            context["images"] = initial_show.images
            try:
                if self.action_mode == "tool_calling":
                    runner = CodeRunner(dispatcher, self.static_info, allowed_tools=frozenset({"show"}))
                    pending = gateway.decide(context, self.tool_specs)
                    decision = await_reply(gateway, pending, bridge, self.events, task_id)
                    if not decision.code:
                        raise GatewayError("未通过 run_python 返回 Python 代码")
                    outcome = runner.execute_cell(decision.code, pending.batch_id, context)
                    if (
                        len(outcome.executed_tools) != 1
                        or outcome.executed_tools[0]["name"] != "show"
                        or outcome.result.get("status") != "ok"
                        or not outcome.images
                    ):
                        raise GatewayError("未正确调用 robo.show 并获取图像")
                    recorded = ToolBatch(pending.batch_id, round_positions(outcome.executed_tools))
                    context["turns"].append(
                        Turn(
                            recorded,
                            round_positions(outcome.result),
                            outcome.images,
                            outcome.call_ids,
                            code=decision.code,
                            tool_call=decision.tool_call,
                        )
                    )
                    pending = gateway.decide(context, self.tool_specs)
                    end = await_reply(gateway, pending, bridge, self.events, task_id)
                    finish = end.finish
                    if finish is None and end.code:
                        finish_runner = CodeRunner(dispatcher, self.static_info, allowed_tools=frozenset())
                        end_outcome = finish_runner.execute_cell(end.code, pending.batch_id, context)
                        if end_outcome.executed_tools:
                            raise GatewayError("自检结束轮禁止调用机器人工具")
                        finish = end_outcome.finish
                    if finish is None or finish.get("status") != "completed":
                        raise GatewayError("主模型未确认工具回执和图片")
                else:
                    pending = gateway.decide(context, self.tool_specs)
                    decision = await_reply(gateway, pending, bridge, self.events, task_id)
                    calls = decision.batch.tools if decision.batch else []
                    if len(calls) != 1 or calls[0]["name"] != "show":
                        raise GatewayError("未返回 show 工具调用")
                    result, images = dispatcher.dispatch_batch(decision.batch, context)
                    if result["status"] != "ok" or not images:
                        raise GatewayError("show 工具参数校验失败")
                    context["turns"].append(Turn(decision.batch, result, images, dispatcher.last_batch_call_ids))
                    pending = gateway.decide(context, self.tool_specs)
                    end = await_reply(gateway, pending, bridge, self.events, task_id)
                    if end.finish is None or end.finish["status"] != "completed":
                        raise GatewayError("主模型未确认工具回执和图片")
                passed["main"] = True
                self.events.line("主模型 API · 通过")
            except GatewayError as exc:
                passed["main"] = False
                self.events.line(f"主模型 API · 失败 · {exc}")

            if self.tool_suite.supports_locate:
                try:
                    loc_args = {"query": "cube"}
                    if default_camera:
                        loc_args["camera"] = default_camera
                    call = ToolCall(dispatcher.next_call_id(), "locate", loc_args)
                    result, _ = dispatcher.dispatch(call, context)
                    if result.get("status") == "error":
                        raise GatewayError(result.get("message", "locate 失败"))
                    passed["backend_locate"] = True
                    self.events.line("后端 locate · 通过")
                except (GatewayError, ValueError) as exc:
                    passed["backend_locate"] = False
                    self.events.line(f"后端 locate · 失败 · {exc}")
        except (BridgeUserStop, BridgeTaskTimeout, BridgeControlFault, KeyboardInterrupt) as exc:
            bridge.emergency_stop(str(exc) or "用户中断")
            self.events.line(f"API 自检中断 · {str(exc) or '用户中断'}")
        finally:
            gateway.release()
            bridge.end_task(task_id)
        required = {"backend_show", "main"}
        if self.tool_suite.supports_locate:
            required.add("backend_locate")
        return {"api_checked": passed, "success": all(passed.get(k) is True for k in required)}

    def close(self) -> None:
        if hasattr(self.gateway, "close"):
            self.gateway.close()
        self.bridge.close()
