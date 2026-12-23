"""MuJoCo simulation backend settings, defaults, and independent config loader."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from urllib.parse import urlsplit


SIM_CONFIG_PATH = Path(__file__).resolve().with_name("config.json")

PERCEPTION_DEFAULTS = {
    "width": 640,
    "height": 480,
    "cube_size_m": 0.05,
    "box_wall_thickness_m": 0.012,
    "min_component_pixels": 25,
    "table_top_z_m": 0.765,
    "check_target_drift": False,
    "max_target_drift_m": 0.008,
    "verification_drift_m": 0.002,
    "locate_noise_m": 0.0,
    "snapshot_cache_size": 16,
    "max_locator_requests": 12,
}

CONTROL_DEFAULTS = {
    "workspace_min_m": [-0.55, -0.03, 0.770],
    "workspace_max_m": [0.55, 0.67, 1.25],
    "max_joint_speed_rad_s": 1.95,
    "max_joint_accel_rad_s2": 6.75,
    "max_tcp_speed_m_s": 0.45,
    "path_sample_joint_rad": 0.012,
    "cartesian_waypoint_m": 0.012,
    "angular_waypoint_deg": 6.0,
    "tracking_tolerance_m": 0.002,
    "tracking_tolerance_deg": 1.0,
    "max_opening_speed_m_s": 0.14,
    "max_payload_kg": 2.0,
    "payload_gravity_compensation": True,
    "max_joint_tracking_error_rad": 0.18,
    "settle_timeout_s": 4.0,
    "collision_penetration_m": 0.0008,
    "carry_clearance_m": 0.115,
}

LOCATOR_PROVIDER_DEFAULTS = {
    "base_url": "https://api.openai.com/v1",
    "api_key": "",
    "model": "",
    "wire_api": "chat_completions",
    "response_mode": "json_schema",
    "output_token_parameter": "max_tokens",
    "reasoning_effort": None,
    "output_tokens": 1024,
    "temperature": None,
    "connect_timeout_s": 2.0,
    "request_deadline_s": 20.0,
    "max_transport_retries": 1,
    "prompt_cache_key": None,
}


def strict_json(text: str):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"重复 JSON 字段：{key}")
            result[key] = value
        return result

    def invalid(_):
        raise ValueError("JSON 不允许 NaN 或 Infinity")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)


def default_sim_config() -> dict:
    return {
        "scene": "template",
        "robot": None,
        "viewer": False,
        "realtime": False,
        "renderer": None,
        "locator_provider": copy.deepcopy(LOCATOR_PROVIDER_DEFAULTS),
        "perception": copy.deepcopy(PERCEPTION_DEFAULTS),
        "control": copy.deepcopy(CONTROL_DEFAULTS),
    }


def validate_locator_provider(provider: dict, *, section: str = "locator_provider") -> None:
    for key in ("base_url", "api_key", "model", "wire_api", "response_mode", "output_token_parameter"):
        if not isinstance(provider.get(key), str):
            raise ValueError(f"{section}.{key} 必须是字符串")
    if not provider["api_key"].strip() or provider["api_key"] in ("你的 API Key", "YOUR_API_KEY"):
        raise ValueError(f"请在 sim/config.json 的 {section}.api_key 中填写 API Key，或用 --demo 验证离线闭环")
    if any(c.isspace() or ord(c) < 32 or ord(c) > 126 for c in provider["api_key"]):
        raise ValueError(f"{section}.api_key 不能包含空格、换行或非 ASCII 字符")
    model = provider["model"].strip()
    if not model or model.startswith("YOUR_") or model == "你的视觉模型 ID":
        raise ValueError(f"请在 sim/config.json 的 {section}.model 中填写定位模型 ID")
    url = urlsplit(provider["base_url"])
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError(f"{section}.base_url 必须是无凭据、无查询参数的 HTTP(S) 服务根地址")
    if url.scheme == "http" and url.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError(f"{section}.base_url 的远程 API 必须使用 HTTPS，HTTP 只支持本机服务")
    if provider["wire_api"] not in ("chat_completions", "responses"):
        raise ValueError(f"{section}.wire_api 只支持 chat_completions / responses")
    if provider["response_mode"] not in ("json_schema", "tools", "json_object", "plain_json"):
        raise ValueError(f"{section}.response_mode 只支持 json_schema / tools / json_object / plain_json")
    if provider["output_token_parameter"] not in ("max_tokens", "max_completion_tokens"):
        raise ValueError(f"{section}.output_token_parameter 只支持 max_tokens / max_completion_tokens")
    if provider.get("reasoning_effort") not in (None, "low", "medium", "high", "xhigh", "max"):
        raise ValueError(f"{section}.reasoning_effort 只支持 null / low / medium / high / xhigh / max")
    temp = provider["temperature"]
    if temp is not None and (
        isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(temp) or not 0 <= temp <= 2
    ):
        raise ValueError(f"{section}.temperature 必须为 null 或 0–2 的数值")
    cache_key = provider.get("prompt_cache_key")
    if cache_key is not None and (not isinstance(cache_key, str) or not cache_key.strip() or len(cache_key) > 128):
        raise ValueError(f"{section}.prompt_cache_key 必须为 null 或 1–128 字符的非空字符串")
    for key in ("connect_timeout_s", "request_deadline_s"):
        value = provider[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{section}.{key} 必须为正数")
    retries = provider["max_transport_retries"]
    if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 5:
        raise ValueError(f"{section}.max_transport_retries 必须是 0–5 的整数")
    tokens = provider["output_tokens"]
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
        raise ValueError(f"{section}.output_tokens 必须为正整数")


def validate_sim_config(config: dict, *, require_locator_auth: bool = False) -> dict:
    defaults = default_sim_config()
    unknown = config.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"未知 MuJoCo 后端配置字段：{sorted(unknown)[0]}")
    result = copy.deepcopy(defaults)
    for key in ("scene", "robot", "viewer", "realtime", "renderer"):
        if key in config:
            result[key] = config[key]
    if "locator_provider" in config:
        if config["locator_provider"] is None:
            result["locator_provider"] = None
        elif not isinstance(config["locator_provider"], dict):
            raise ValueError("locator_provider 必须是 JSON 对象或 null")
        else:
            lp_unknown = config["locator_provider"].keys() - LOCATOR_PROVIDER_DEFAULTS.keys()
            if lp_unknown:
                raise ValueError(f"未知配置字段：locator_provider.{sorted(lp_unknown)[0]}")
            result["locator_provider"].update(config["locator_provider"])
    for section in ("perception", "control"):
        if section in config:
            values = config[section]
            if not isinstance(values, dict):
                raise ValueError(f"MuJoCo 配置节格式错误：{section}")
            sec_unknown = values.keys() - defaults[section].keys()
            if sec_unknown:
                raise ValueError(f"未知配置字段：{section}.{sorted(sec_unknown)[0]}")
            result[section].update(values)
    for section in ("perception", "control"):
        for name, value in result[section].items():
            default = defaults[section][name]
            if isinstance(default, (int, float)) and not isinstance(default, bool):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"配置数值无效：{section}.{name}")
                if name == "locate_noise_m":
                    if value < 0:
                        raise ValueError(f"配置必须为非负数：{section}.{name}")
                elif value <= 0:
                    raise ValueError(f"配置必须为正数：{section}.{name}")
                if isinstance(default, int) and not isinstance(value, int):
                    raise ValueError(f"配置必须为整数：{section}.{name}")
            elif isinstance(default, bool) and not isinstance(value, bool):
                raise ValueError(f"配置必须为布尔值：{section}.{name}")
    for name in ("workspace_min_m", "workspace_max_m"):
        value = result["control"][name]
        if not isinstance(value, list) or len(value) != 3 or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value
        ):
            raise ValueError(f"{name} 必须包含三个有限数值")
    if any(a >= b for a, b in zip(result["control"]["workspace_min_m"], result["control"]["workspace_max_m"])):
        raise ValueError("工作空间下限必须小于上限")
    if not 160 <= result["perception"]["width"] <= 960 or not 120 <= result["perception"]["height"] <= 720:
        raise ValueError("图像分辨率超出当前场景的离屏渲染范围")
    if result["renderer"] not in (None, "osmesa", "glfw", "egl"):
        raise ValueError("renderer 只支持 null / osmesa / glfw / egl")
    if require_locator_auth and result["locator_provider"] is not None:
        validate_locator_provider(result["locator_provider"])
    return result


def load_sim_config(
    path: str | Path = SIM_CONFIG_PATH,
    *,
    overrides: dict | None = None,
    require_locator_auth: bool = False,
) -> dict:
    raw = strict_json(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("sim 配置文件必须是 JSON 对象")
    merged = copy.deepcopy(raw)
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                merged[key] = value
    return validate_sim_config(merged, require_locator_auth=require_locator_auth)
