"""Backend-agnostic CLI entry point for running Harness + Bridge."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import os
from pathlib import Path
import sys

from .config import DEFAULT_CONFIG, DEFAULTS, SUPPORTED_ACTION_MODES, load_config, validate_bridge_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Harness 与 Bridge 配置文件（默认 config.json）")
    parser.add_argument("--backend-url", help="快捷切换到 HTTP 模式并连接到指定后端 URL（不读取 sim/config.json）")
    parser.add_argument("--task", help="启动后先执行此任务，再等待终端输入；可包含多步")
    parser.add_argument("--once", action="store_true", help="只执行 --task 后退出；不指定任务时默认执行“查看桌面”")
    parser.add_argument("--demo", action="store_true", help="使用进程内主模型替身运行离线演示")
    parser.add_argument("--check-api", action="store_true", help="检查主模型与后端 show/locate 连通性")
    parser.add_argument("--plain", action="store_true", help="在持续会话中使用普通终端输入和详细日志")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="开启调试模式：每次工具调用在控制台输出完整调用参数与回执，并在调用 measure 时可视化所选点位",
    )
    parser.add_argument(
        "--context-mode",
        choices=("full", "dynamic"),
        default="full",
        help="主模型上下文模式。full（默认）保留完整任务历史，dynamic 按原规则裁剪",
    )
    parser.add_argument(
        "--action-mode",
        choices=SUPPORTED_ACTION_MODES,
        default=None,
        help="主模型工具调用模式：tool_calling（默认，原生工具调用 + Python 代码执行）或 json（结构化 JSON 批次）",
    )
    parser.add_argument("--output-dir", type=Path, help="迁移兼容参数，运行记录仅输出到终端")
    parser.add_argument("--stop-file", type=Path, help="该文件出现时触发急停并受控停止")

    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    once = args.once or args.check_api

    try:
        if args.demo and args.config == DEFAULT_CONFIG and not args.config.exists():
            config = copy.deepcopy(DEFAULTS)
        else:
            config = load_config(args.config)

        if args.backend_url:
            config["bridge"] = validate_bridge_config({"type": "http", "base_url": args.backend_url})

        if once and not args.task:
            args.task = "查看桌面"

        if args.stop_file and args.stop_file.exists():
            raise ValueError("停止文件已存在，请先移除它再启动")

        from .session import run_session

        interactive = sys.stdin.isatty() and sys.stdout.isatty() and os.getenv("TERM") != "dumb"
        terminal = nullcontext()
        if interactive and not once and not args.plain:
            from .terminal_ui import TerminalUI

            terminal = TerminalUI()
        with terminal as terminal_ui:
            if terminal_ui is None and args.output_dir is not None:
                print("运行记录仅输出到终端", flush=True)
            result = run_session(
                config,
                demo=args.demo,
                stop_file=args.stop_file,
                initial_task=args.task,
                once=once,
                check_api=args.check_api,
                context_mode=args.context_mode,
                action_mode=args.action_mode,
                terminal_ui=terminal_ui,
                debug=args.debug,
                non_interactive=not interactive,
            )
        if once:
            return 0 if result["success"] else 1
        if terminal_ui is not None and result["status"] == "failed":
            print(f"控制故障 · {result['reason']}", file=sys.stderr, flush=True)
        return 0 if result["status"] in ("exited", "stopped") else 1
    except (ValueError, OSError, ImportError) as exc:
        print(f"启动失败：{exc}", file=sys.stderr)
        return 2
