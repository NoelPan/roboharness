"""Harness + Bridge configuration (`provider`, `runtime`, `tools`, and `bridge`)."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from urllib.parse import urlsplit

from bridge.protocol import strict_json

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config.json"

PROVIDER_DEFAULTS = {
    "base_url": "https://api.openai.com/v1",
    "api_key": "",
    "model": "",
    "wire_api": "chat_completions",
    "response_mode": "json_object",
    "output_token_parameter": "max_tokens",
    "reasoning_effort": None,
    "output_tokens": 1024,
    "temperature": None,
    "connect_timeout_s": 2.0,
    "request_deadline_s": 20.0,
    "max_transport_retries": 1,
    "prompt_cache_key": None,
    "max_inflight_per_episode": 1,
}

DEFAULT_ACTION_MODE = "tool_calling"
SUPPORTED_ACTION_MODES = ("tool_calling", "json")

RUNTIME_DEFAULTS = {
    "max_decisions": 128,
    "task_deadline_s": 300.0,
    "action_mode": DEFAULT_ACTION_MODE,
}

TOOLS_DEFAULTS = {
    "get_info": True,
    "measure": True,
    "wait": True,
    "update_plan": False,
    "edit_skill": False,
}

MUJOCO_BRIDGE_DEFAULTS = {
    "type": "mujoco",
    "config": None,
}

HTTP_BRIDGE_DEFAULTS = {
    "type": "http",
    "base_url": "http://127.0.0.1:8765",
    "api_key": "",
    "connect_timeout_s": 3.0,
    "request_timeout_s": 60.0,
    "stop_timeout_s": 3.0,
    "headers": {},
}

DEFAULTS = {
    "provider": copy.deepcopy(PROVIDER_DEFAULTS),
    "runtime": copy.deepcopy(RUNTIME_DEFAULTS),
    "tools": copy.deepcopy(TOOLS_DEFAULTS),
    "bridge": copy.deepcopy(MUJOCO_BRIDGE_DEFAULTS),
}


def validate_bridge_config(bridge: dict) -> dict:
    if not isinstance(bridge, dict):
        raise ValueError("bridge 配置必须是 JSON 对象")
    bridge_type = bridge.get("type", "mujoco")
    if not isinstance(bridge_type, str) or not bridge_type.strip():
        raise ValueError("bridge.type 必须是非空字符串")

    if bridge_type == "mujoco":
        merged = copy.deepcopy(MUJOCO_BRIDGE_DEFAULTS)
        unknown = bridge.keys() - merged.keys()
        if unknown:
            raise ValueError(
                f"未知 bridge 字段：{sorted(unknown)[0]}（MuJoCo 后端参数请配置在 sim/config.json 中）"
            )
        merged.update(bridge)
        if merged["config"] is not None and not isinstance(merged["config"], str):
            raise ValueError("bridge.config 必须是路径字符串或 null")
        return merged

    if bridge_type == "http":
        merged = copy.deepcopy(HTTP_BRIDGE_DEFAULTS)
        unknown = bridge.keys() - merged.keys()
        if unknown:
            raise ValueError(f"未知 HTTP bridge 配置字段：{sorted(unknown)[0]}")
        merged.update(bridge)
        url = urlsplit(merged["base_url"])
        if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("bridge.base_url 必须是无凭据、无查询参数的 HTTP(S) 服务根地址")
        if not isinstance(merged["api_key"], str):
            raise ValueError("bridge.api_key 必须是字符串")
        if not isinstance(merged["headers"], dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in merged["headers"].items()
        ):
            raise ValueError("bridge.headers 必须是字符串键值对字典")
        for key in ("connect_timeout_s", "request_timeout_s", "stop_timeout_s"):
            value = merged[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"bridge.{key} 必须为正数")
        return merged

    if ":" in bridge_type:
        return copy.deepcopy(bridge)

    raise ValueError(f"不支持的 bridge.type：{bridge_type}（可选 mujoco / http 或 module.path:ClassName）")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    raw = strict_json(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("配置必须是 JSON 对象")
    result = copy.deepcopy(DEFAULTS)
    for section, values in raw.items():
        if section not in result or not isinstance(values, dict):
            raise ValueError(f"未知配置节或格式错误：{section}（后端参数请放在各后端独立配置如 sim/config.json 中）")
        if section == "bridge":
            result["bridge"] = validate_bridge_config(values)
            continue
        unknown = values.keys() - DEFAULTS[section].keys()
        if unknown:
            raise ValueError(f"未知配置字段：{section}.{sorted(unknown)[0]}")
        result[section].update(values)
    for section in ("provider", "runtime", "tools"):
        for name, value in result[section].items():
            default = DEFAULTS[section][name]
            if isinstance(default, (int, float)) and not isinstance(default, bool):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"配置数值无效：{section}.{name}")
                if name == "max_transport_retries":
                    if value < 0 or value > 5 or int(value) != value:
                        raise ValueError(f"重试次数必须是 0–5 的整数：{section}.{name}")
                elif value <= 0:
                    raise ValueError(f"配置必须为正数：{section}.{name}")
                if isinstance(default, int) and not isinstance(value, int):
                    raise ValueError(f"配置必须为整数：{section}.{name}")
            elif isinstance(default, bool) and not isinstance(value, bool):
                raise ValueError(f"配置必须为布尔值：{section}.{name}")
    if result["runtime"]["action_mode"] not in SUPPORTED_ACTION_MODES:
        raise ValueError(f"runtime.action_mode 只支持 {' / '.join(SUPPORTED_ACTION_MODES)}")
    if result["provider"]["max_inflight_per_episode"] != 1:
        raise ValueError("当前实现只允许一个在途模型请求")
    return result


SUPPORTED_WIRE_APIS = ("chat_completions", "responses", "anthropic", "gemini")


def validate_provider(provider: dict, *, section: str = "provider") -> None:
    for key in ("base_url", "api_key", "model", "wire_api", "response_mode", "output_token_parameter"):
        if not isinstance(provider.get(key), str):
            raise ValueError(f"{section}.{key} 必须是字符串")
    if not provider["api_key"].strip() or provider["api_key"] in ("你的 API Key", "YOUR_API_KEY"):
        raise ValueError(f"请在配置文件的 {section}.api_key 中填写 API Key，或用 --demo 验证离线闭环")
    if any(c.isspace() or ord(c) < 32 or ord(c) > 126 for c in provider["api_key"]):
        raise ValueError(f"{section}.api_key 不能包含空格、换行或非 ASCII 字符")
    model = provider["model"].strip()
    if not model or model.startswith("YOUR_") or model == "你的视觉模型 ID":
        raise ValueError(f"请在配置文件的 {section}.model 中填写模型 ID")
    url = urlsplit(provider["base_url"])
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError(f"{section}.base_url 必须是无凭据、无查询参数的 HTTP(S) 服务根地址，例如 https://api.openai.com/v1")
    if url.scheme == "http" and url.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError(f"{section}.base_url 的远程 API 必须使用 HTTPS，HTTP 只支持本机服务")
    if provider["wire_api"] not in SUPPORTED_WIRE_APIS:
        raise ValueError(f"{section}.wire_api 只支持 {' / '.join(SUPPORTED_WIRE_APIS)}")
    if provider["response_mode"] not in ("json_schema", "tools", "json_object", "plain_json"):
        raise ValueError(f"{section}.response_mode 只支持 json_schema / tools / json_object / plain_json")
    if provider["output_token_parameter"] not in ("max_tokens", "max_completion_tokens"):
        raise ValueError(f"{section}.output_token_parameter 只支持 max_tokens / max_completion_tokens")
    if provider.get("reasoning_effort") not in (None, "low", "medium", "high", "xhigh", "max"):
        raise ValueError(f"{section}.reasoning_effort 只支持 null / low / medium / high / xhigh / max")
    temp = provider["temperature"]
    max_temp = 1 if provider["wire_api"] == "anthropic" else 2
    if temp is not None and (
        isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(temp) or not 0 <= temp <= max_temp
    ):
        raise ValueError(f"{section}.temperature 必须为 null 或 0–{max_temp} 的数值")
    cache_key = provider.get("prompt_cache_key")
    if cache_key is not None and (not isinstance(cache_key, str) or not cache_key.strip() or len(cache_key) > 128):
        raise ValueError(f"{section}.prompt_cache_key 必须为 null 或 1–128 字符的非空字符串")
