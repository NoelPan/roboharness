"""Dynamic bridge factory connecting Harness to bundled MuJoCo, HTTP endpoints, or custom plugins."""

from __future__ import annotations

import importlib

from .base import RobotBridge


def create_bridge(
    bridge_config: dict,
    *,
    events=None,
    demo: bool = False,
    stop_file=None,
    stop_requested=None,
    locator=None,
    debug: bool = False,
) -> RobotBridge:
    bridge_type = bridge_config.get("type", "mujoco")
    if bridge_type == "mujoco":
        from .mujoco import MuJoCoBridge

        return MuJoCoBridge(
            sim_config=bridge_config.get("config"),
            events=events,
            demo=demo,
            stop_file=stop_file,
            stop_requested=stop_requested,
            locator=locator,
            debug=debug,
        )
    if bridge_type == "http":
        from .http_client import HttpBridge

        return HttpBridge(
            bridge_config,
            stop_file=stop_file,
            stop_requested=stop_requested,
        )
    if ":" in bridge_type:
        module_name, _, class_name = bridge_type.partition(":")
        module = importlib.import_module(module_name)
        bridge_cls = getattr(module, class_name)
        bridge = bridge_cls(
            bridge_config,
            events=events,
            demo=demo,
            stop_file=stop_file,
            stop_requested=stop_requested,
        )
        if not isinstance(bridge, RobotBridge):
            raise TypeError(f"自定义桥接类 {bridge_type} 必须继承 RobotBridge")
        return bridge
    raise ValueError(f"不支持的 bridge.type：{bridge_type}（可选 mujoco / http 或 module.path:ClassName）")
