"""Terminal task loop sharing one live RobotBridge connection."""

from __future__ import annotations

import codecs
import os
import select
import sys

from bridge.factory import create_bridge
from bridge.protocol import BridgeControlFault, BridgeUserStop

from .banner import format_plain_banner
from .config import DEFAULT_ACTION_MODE, SUPPORTED_ACTION_MODES, TOOLS_DEFAULTS
from .episode import Harness
from .events import EventLog, redact
from .gateway import ModelGateway
from .protocol import EXIT_COMMANDS


class TerminalInput:
    """Poll complete lines without blocking the owning thread."""

    def __init__(self, stream=None):
        stream = sys.stdin if stream is None else stream
        self.fd = stream.fileno()
        self.decoder = codecs.getincrementaldecoder(stream.encoding or "utf-8")(errors="replace")
        self.buffer = ""
        self.eof = False

    def poll(self):
        if "\n" not in self.buffer and not self.eof and select.select([self.fd], [], [], 0)[0]:
            chunk = os.read(self.fd, 4096)
            self.eof = not chunk
            self.buffer += self.decoder.decode(chunk, final=self.eof)
        if "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            return line.rstrip("\r")
        if self.eof:
            if self.buffer:
                line, self.buffer = self.buffer, ""
                return line.rstrip("\r")
            raise EOFError
        return None

    def set_waiting(self, waiting):
        if waiting:
            print("\n请输入任务指令（exit 退出）：\n> ", end="", flush=True)


def wait_for_task(bridge, terminal, *, paused=False):
    terminal.set_waiting(True)
    try:
        while True:
            bridge.check_abort()
            line = terminal.poll()
            if line is not None:
                task = line.strip()
                if task:
                    return task
                terminal.set_waiting(True)
            bridge.idle_tick(0.02, paused=paused)
    finally:
        terminal.set_waiting(False)


def run_session(
    config: dict,
    *,
    bridge=None,
    demo: bool = False,
    stop_file=None,
    initial_task: str | None = None,
    input_stream=None,
    once: bool = False,
    check_api: bool = False,
    context_mode: str = "full",
    action_mode: str | None = None,
    terminal_ui=None,
    debug: bool = False,
    non_interactive: bool = False,
):
    provider = config["provider"]
    bridge_config = config.get("bridge", {"type": "mujoco"})
    effective_action_mode = action_mode or (config.get("runtime") or {}).get("action_mode") or DEFAULT_ACTION_MODE
    if effective_action_mode not in SUPPORTED_ACTION_MODES:
        raise ValueError(f"action_mode 只支持 {' / '.join(SUPPORTED_ACTION_MODES)}")
    tools_cfg = {**TOOLS_DEFAULTS, **(config.get("tools") or {})}
    if once or check_api or non_interactive:
        tools_cfg["update_plan"] = False
        tools_cfg["edit_skill"] = False
    effective_runtime = {**(config.get("runtime") or {}), "action_mode": effective_action_mode}
    effective_config = {**config, "runtime": effective_runtime, "tools": tools_cfg}
    gateway = (
        None
        if demo
        else ModelGateway(provider, context_mode=context_mode, action_mode=effective_action_mode)
    )
    base_secrets = list(gateway.secrets if gateway is not None else (provider.get("api_key", ""),))
    if bridge_config.get("api_key"):
        base_secrets.append(bridge_config["api_key"])
    events = EventLog(secrets=tuple(s for s in base_secrets if s), display=terminal_ui, debug=debug)
    stop_requested = terminal_ui.stop_requested.is_set if terminal_ui is not None else None

    owns_bridge = bridge is None
    if bridge is None:
        bridge = create_bridge(
            bridge_config,
            events=events,
            demo=demo,
            stop_file=stop_file,
            stop_requested=stop_requested,
            debug=debug,
        )
    if getattr(bridge, "secrets", ()):
        events.secrets = tuple(dict.fromkeys((*events.secrets, *bridge.secrets)))
    secrets = events.secrets

    harness = None
    paused = False
    counts = {"tasks": 0, "completed": 0}
    try:
        if demo:
            from .demo_policy import DemoGateway

            gateway = DemoGateway(action_mode=effective_action_mode)
            main_model = "demo-main"
            effort = "n/a"
        else:
            main_model = gateway.model
            effort = gateway.provider.get("reasoning_effort") or "default"
        harness = Harness(bridge, gateway, effective_config, events, debug=debug, action_mode=effective_action_mode)
        if terminal_ui is not None:
            terminal_ui.show_banner()
            terminal_ui.set_metadata(
                model=redact(main_model, secrets),
                effort=redact(effort, secrets),
                context_tokens=events.context_tokens,
                tokens=events.total_tokens,
            )
            if debug:
                events.debug_line("[DEBUG] 调试模式已开启（完整工具调用/回执与 measure 点位可视化）")
        else:
            print(f"\n{format_plain_banner()}\n", flush=True)
            mode = "离线自检" if demo and check_api else "离线演示" if demo else "API 自检" if check_api else "在线模式"
            events.line(f"{mode} · {bridge.summary_label()} · 主模型 {main_model} · 动作模式 {effective_action_mode}")
            if not demo:
                events.line(f"主模型上下文 · {context_mode}")
            if debug:
                events.debug_line("[DEBUG] 调试模式已开启（完整工具调用/回执与 measure 点位可视化）")
            disabled_tools = [name for name, enabled in (effective_config.get("tools") or {}).items() if not enabled]
            if disabled_tools:
                events.line(f"已关闭工具 · {', '.join(disabled_tools)}")
        bridge.warmup()
        if check_api:
            return harness.check_api()
        if once:
            return harness.run_task(initial_task)
        terminal = terminal_ui if terminal_ui is not None else TerminalInput(input_stream)
        guidance_ui = terminal_ui if not demo else None
        task = initial_task
        while True:
            if task is None:
                try:
                    task = wait_for_task(bridge, terminal, paused=paused)
                except EOFError:
                    break
                except BridgeControlFault as exc:
                    bridge.emergency_stop(str(exc))
                    paused = True
                    events.line(f"后端已暂停 · {exc}")
                    continue
            if task.lower() in EXIT_COMMANDS:
                break
            if paused:
                events.line("后端已暂停，请退出并重新启动后再执行动作")
            else:
                if guidance_ui is not None:
                    guidance_ui.set_running(True)
                try:
                    result = harness.run_task(
                        task,
                        take_guidance=guidance_ui.take_guidance if guidance_ui else None,
                    )
                finally:
                    if guidance_ui is not None:
                        for message in guidance_ui.set_running(False):
                            events.line(f"任务已结束，引导未送达 · {message}", kind="user")
                counts["tasks"] += 1
                counts["completed"] += int(result["success"])
                paused = result["requires_restart"]
                if result["exit_session"]:
                    return {"status": "stopped", **counts}
            task = None
        return {"status": "exited", **counts}
    except (BridgeUserStop, KeyboardInterrupt) as exc:
        bridge.emergency_stop(str(exc) or "用户中断")
        events.line(f"会话已停止 · {str(exc) or '用户中断'}")
        return {"status": "stopped", "success": False, **counts}
    except BridgeControlFault as exc:
        bridge.emergency_stop(str(exc))
        if terminal_ui is None:
            events.line(f"控制故障 · {exc}")
        return {"status": "failed", "success": False, "reason": redact(str(exc), secrets), **counts}
    finally:
        if harness is not None and hasattr(harness.gateway, "close"):
            harness.gateway.close()
        if owns_bridge:
            bridge.close()
