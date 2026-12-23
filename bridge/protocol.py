"""Backend-agnostic protocol primitives, JSON validation, telemetry quantization, and bridge exceptions."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math

from jsonschema import Draft202012Validator


class ProtocolError(ValueError):
    pass


class BridgeError(RuntimeError):
    """Base error for bridge lifecycle and transport failures."""


class BridgeToolError(ValueError):
    """Structured tool-level error returned to the model as an error receipt."""

    def __init__(self, code: str, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.details = dict(details) if details else {}


class BridgeControlFault(BridgeError):
    """Non-recoverable physical or controller fault; session pauses until reset."""


class BridgeUnknownExecution(BridgeControlFault):
    """Action execution state is unknown after an unexpected failure."""


class BridgeUserStop(BridgeError):
    """User-initiated stop (Ctrl-C, stop file, or viewer closed)."""


class BridgeTaskTimeout(BridgeError):
    """Task exceeded wall-clock deadline."""


def strict_json(text: str):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid(_):
        raise ValueError("JSON does not allow NaN or Infinity")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)


def object_schema(properties, required=(), *, additional_properties=False):
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": additional_properties,
    }


def vector_schema(length: int):
    return {"type": "array", "items": {"type": "number"}, "minItems": length, "maxItems": length}


def nullable_schema(schema: dict):
    return {"anyOf": [schema, {"type": "null"}]}


TEXT = {"type": "string", "minLength": 1, "maxLength": 4096}
MAX_CALLS = 32
POSITION_DECIMALS = 4
MILLIMETER_DECIMALS = POSITION_DECIMALS - 3
ANGLE_DECIMALS = 2
RADIAN_DECIMALS = 3
FORCE_DECIMALS = 2
MASS_DECIMALS = 3
TIME_DECIMALS = 2
UNIT_VECTOR_DECIMALS = 4
_FIELD_DECIMALS = (
    ("_m", POSITION_DECIMALS),
    ("_deg", ANGLE_DECIMALS),
    ("_rad", RADIAN_DECIMALS),
    ("_n", FORCE_DECIMALS),
    ("_kg", MASS_DECIMALS),
    ("_s", TIME_DECIMALS),
    ("_tcp", UNIT_VECTOR_DECIMALS),
    ("_dir", UNIT_VECTOR_DECIMALS),
    ("_axis", UNIT_VECTOR_DECIMALS),
    ("normal_world", UNIT_VECTOR_DECIMALS),
    ("direction_world", UNIT_VECTOR_DECIMALS),
)

TOOL_CALL_SCHEMA = object_schema(
    {
        "name": TEXT,
        "arguments": {"type": "object"},
        "steps": {"type": "integer", "minimum": 0},
        "feed": {"type": "boolean", "default": True},
    },
    ("name", "arguments", "steps"),
)
TOOL_BATCH_SCHEMA = object_schema(
    {
        "tools": {"type": "array", "items": TOOL_CALL_SCHEMA, "minItems": 1, "maxItems": MAX_CALLS},
    },
    ("tools",),
)

SELECTION = object_schema(
    {
        "status": {"enum": ["found", "partial", "ambiguous", "not_found"]},
        "matches": {
            "type": "array",
            "maxItems": 1,
            "items": object_schema(
                {
                    "description": TEXT,
                    "ids": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 64,
                        "uniqueItems": True,
                        "items": TEXT,
                    },
                },
                ("description", "ids"),
            ),
        },
        "unresolved": {"type": "array", "maxItems": 64, "items": TEXT},
    },
    ("status", "matches", "unresolved"),
)


@dataclass(frozen=True)
class ToolCall:
    call_id: int
    name: str
    arguments: dict
    batch_id: int | None = None
    step: int = 0


@dataclass(frozen=True)
class ToolBatch:
    batch_id: int
    tools: list[dict]


@dataclass(frozen=True)
class ActionCommand:
    """One atomic robot actuation command (move or grip) inside a step."""

    call_id: int | str
    tool: str
    arguments: dict
    batch_id: int | None = None
    step: int | None = None


@dataclass(frozen=True)
class ToolResult:
    """Standardized return value from any bridge tool invocation."""

    payload: dict
    images: tuple[bytes, ...] = ()
    warnings: tuple[dict, ...] = ()
    meta: dict = field(default_factory=dict)


def error_payload(code: str, message: str, **extra) -> dict:
    return {"status": "error", "code": code, "message": message, **extra}


def compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _field_decimals(key, inherited):
    for suffix, digits in _FIELD_DECIMALS:
        if key.endswith(suffix):
            return digits
    return inherited


def quantize_telemetry(value, *, decimals=None):
    """Copy structured telemetry with unit-appropriate float precision."""
    if isinstance(value, dict):
        return {key: quantize_telemetry(item, decimals=_field_decimals(key, decimals)) for key, item in value.items()}
    if isinstance(value, list):
        return [quantize_telemetry(item, decimals=decimals) for item in value]
    if isinstance(value, tuple):
        return tuple(quantize_telemetry(item, decimals=decimals) for item in value)
    if decimals is not None and isinstance(value, float) and math.isfinite(value):
        return round(value, decimals) or 0
    return value


def round_positions(value, *, meters=False):
    return quantize_telemetry(value, decimals=POSITION_DECIMALS if meters else None)


def compact_pad_feedback(pad_feedback):
    if not isinstance(pad_feedback, dict):
        return pad_feedback
    if pad_feedback.get("status") == "no_contact":
        return "no_contact"
    result = {"status": pad_feedback["status"]}
    if pad_feedback.get("forces_n"):
        result["forces_n"] = pad_feedback["forces_n"]
    return quantize_telemetry(result)


def compact_arm_state(arm_state):
    if not isinstance(arm_state, dict) or "tcp" not in arm_state:
        return quantize_telemetry(arm_state)
    result = {
        "tcp": arm_state["tcp"],
        "opening_m": arm_state["opening_m"],
        "contact": compact_pad_feedback(arm_state["pad_feedback"])
        if "pad_feedback" in arm_state else arm_state.get("contact"),
    }
    drive = arm_state.get("drive_target_opening_m")
    if drive is not None and abs(drive - arm_state["opening_m"]) > 0.002:
        result["drive_target_opening_m"] = drive
    return quantize_telemetry(result)


def compact_state(state):
    if not isinstance(state, dict):
        return quantize_telemetry(state)
    if "arms" in state and isinstance(state["arms"], dict):
        return {"arms": {name: compact_arm_state(arm) for name, arm in state["arms"].items()}}
    return compact_arm_state(state)


_VOLATILE_ARM_FIELDS = frozenset({"initial_state", "tcp_origin", "tcp_parent_body", "tcp_origin_in_parent_m"})
_CALIBRATION_CAMERA_FIELDS = frozenset({"native_resolution_px", "sensor_size_m", "focal_length_m"})


def static_device(device):
    """Strip volatile and non-decision calibration fields so static metadata stays cache-stable."""
    if not isinstance(device, dict):
        return quantize_telemetry(device)
    result = {}
    for key, value in device.items():
        if key in _VOLATILE_ARM_FIELDS:
            continue
        if key == "arms" and isinstance(value, dict):
            cleaned = {
                arm: quantize_telemetry({k: v for k, v in info.items() if k not in _VOLATILE_ARM_FIELDS})
                if isinstance(info, dict) else info
                for arm, info in value.items()
            }
            specs = list(cleaned.values())
            if len(specs) > 1 and all(spec == specs[0] for spec in specs[1:]):
                result["arms"] = list(cleaned)
                result["arm_spec"] = specs[0]
            elif len(specs) > 1 and all(isinstance(spec, dict) for spec in specs):
                common_keys = [
                    k for k in specs[0]
                    if all(k in spec and spec[k] == specs[0][k] for spec in specs[1:])
                ]
                if common_keys:
                    result["arm_spec"] = {k: specs[0][k] for k in common_keys}
                    result["arms"] = {
                        arm: {k: v for k, v in info.items() if k not in common_keys}
                        for arm, info in cleaned.items()
                    }
                else:
                    result["arms"] = cleaned
            else:
                result["arms"] = cleaned
        elif key in ("camera_parameters", "cameras") and isinstance(value, dict):
            cameras = {}
            for name, params in value.items():
                if not isinstance(params, dict):
                    cameras[name] = params
                    continue
                is_fixed = params.get("parent_body") == "world" or params.get("mount") == "world"
                entry = {}
                for k, v in params.items():
                    if k in _CALIBRATION_CAMERA_FIELDS:
                        continue
                    if k == "initial_pose_world":
                        if is_fixed:
                            entry["pose_world"] = v
                    elif k == "parent_body" and is_fixed:
                        continue
                    else:
                        entry[k] = v
                cameras[name] = entry
            result[key] = cameras
        else:
            result[key] = value
    return quantize_telemetry(result)


def agent_feedback(item):
    if item["name"] != "locate" or "objects" not in item:
        return item
    fields = ("position_m", "euler_deg", "size_local_m")
    objects = [
        quantize_telemetry({field: obj[field] for field in fields if field in obj})
        for obj in item["objects"]
    ]
    return {**item, "objects": objects}


def compact_tool_feedback(tool: str, result: dict) -> dict:
    """Compact raw tool result payload for model history while keeping all decision-relevant fields."""
    if tool == "move":
        status = result["status"]
        compacted: dict = {"status": status}
        if status == "aborted":
            for key in ("executed", "actual"):
                if result.get(key) is not None:
                    compacted[key] = result[key]
            if result.get("warnings"):
                compacted["warnings"] = result["warnings"]
        elif (
            status == "ok"
            and result.get("reached", True)
            and not result.get("approximate")
        ):
            for key in ("actual", "path"):
                if result.get(key) is not None:
                    compacted[key] = result[key]
            for key in ("note", "warnings"):
                if result.get(key):
                    compacted[key] = result[key]
        else:
            is_error = status == "error"
            moved = result.get("executed") != "none"
            if is_error:
                for key in ("code", "message", "executed"):
                    if result.get(key) is not None:
                        compacted[key] = result[key]
            for key in ("actual", "target"):
                if result.get(key) is not None:
                    compacted[key] = result[key]
            if moved:
                if result.get("path") is not None:
                    compacted["path"] = result["path"]
                planned = result.get("planned")
                planned_differs = planned is not None and planned != result.get("target")
                if planned_differs:
                    compacted["planned"] = planned
                for key in ("position_error_m", "rotation_error_deg"):
                    if result.get(key) is not None:
                        compacted[key] = result[key]
                orient_err = result.get("orientation_error_deg")
                rot_err = result.get("rotation_error_deg")
                if (
                    planned_differs
                    and orient_err is not None
                    and (rot_err is None or abs(orient_err - rot_err) > 0.5)
                ):
                    compacted["orientation_error_deg"] = orient_err
            if not is_error and result.get("reached") is False:
                compacted["reached"] = False
            if result.get("approximate"):
                compacted["approximate"] = True
            for key in ("note", "alternatives", "warnings"):
                if result.get(key):
                    compacted[key] = result[key]
        if "contact" in result:
            contact = compact_pad_feedback(result["contact"])
            if contact != "no_contact":
                compacted["contact"] = contact
        return compacted
    if result.get("status") == "error":
        compacted = {"status": result["status"]}
        for key in ("code", "message", "executed", "actual", "measured_opening_m", "camera"):
            if result.get(key) is not None:
                compacted[key] = result[key]
        if result.get("warnings"):
            compacted["warnings"] = result["warnings"]
        return compacted
    if tool == "locate":
        compacted = {"status": result["status"]}
        objects = [
            {k: obj[k] for k in ("position_m", "euler_deg", "size_local_m") if k in obj}
            for obj in result.get("objects", ())
        ]
        if objects:
            compacted["objects"] = objects
        if result.get("camera") is not None:
            compacted["camera"] = result["camera"]
        for key in ("unresolved", "note", "warnings"):
            if result.get(key):
                compacted[key] = result[key]
        return compacted
    if tool == "grip":
        compacted = {"status": result["status"]}
        if result["status"] == "aborted" and result.get("executed") is not None:
            compacted["executed"] = result["executed"]
        if "measured_opening_m" in result:
            compacted["measured_opening_m"] = result["measured_opening_m"]
        if "contact" in result:
            compacted["contact"] = compact_pad_feedback(result["contact"])
        drive = result.get("drive_target_opening_m")
        if (
            drive is not None
            and "measured_opening_m" in result
            and abs(drive - result["measured_opening_m"]) > 0.002
        ):
            compacted["drive_target_opening_m"] = drive
        for key in ("note", "warnings"):
            if result.get(key):
                compacted[key] = result[key]
        return compacted
    if tool == "get_info":
        compacted = {"status": result.get("status", "ok")}
        if "static" in result:
            compacted["static"] = static_device(result["static"])
        if "state" in result:
            compacted["state"] = compact_state(result["state"])
        for key in ("note", "warnings"):
            if result.get(key):
                compacted[key] = result[key]
        return compacted
    if tool == "measure":
        compacted = {"status": result.get("status", "ok")}
        if "points" in result and result["points"] is not None:
            points = []
            for item in result["points"]:
                entry: dict = {}
                if item.get("label"):
                    entry["label"] = item["label"]
                elif "index" in item:
                    entry["index"] = item["index"]
                if item.get("status") not in (None, "ok"):
                    entry["status"] = item["status"]
                for k in ("position_m", "depth_m", "normal_world"):
                    if item.get(k) is not None:
                        entry[k] = item[k]
                points.append(entry)
            compacted["points"] = points
        if "vectors" in result and result["vectors"] is not None:
            vectors = []
            for item in result["vectors"]:
                entry = {}
                if item.get("label"):
                    entry["label"] = item["label"]
                elif "index" in item:
                    entry["index"] = item["index"]
                item_status = item.get("status")
                if item_status not in (None, "ok"):
                    entry["status"] = item_status
                for k in ("point1_position_m", "point2_position_m"):
                    if item.get(k) is not None:
                        entry[k] = item[k]
                if item_status == "degenerate":
                    if item.get("length_m") is not None:
                        entry["length_m"] = item["length_m"]
                else:
                    for k in ("delta_m", "length_m", "direction_world", "yaw_deg", "elevation_deg"):
                        if item.get(k) is not None:
                            entry[k] = item[k]
                vectors.append(entry)
            compacted["vectors"] = vectors
        if result.get("camera") is not None:
            compacted["camera"] = result["camera"]
        for key in ("note", "warnings"):
            if result.get(key):
                compacted[key] = result[key]
        return compacted
    if tool == "wait":
        compacted = {"status": result.get("status", "ok")}
        if "waited_s" in result:
            compacted["waited_s"] = result["waited_s"]
        if "state" in result:
            compacted["state"] = compact_state(result["state"])
        for key in ("note", "warnings"):
            if result.get(key):
                compacted[key] = result[key]
        return compacted
    return result


def validate(value, schema):
    try:
        json.dumps(value, allow_nan=False)
    except (ValueError, OverflowError, TypeError, RecursionError) as exc:
        raise ProtocolError("Arguments must be valid JSON with finite numbers") from exc
    for error in Draft202012Validator(schema).iter_errors(value):
        path = ".".join(str(i) for i in error.absolute_path)
        raise ProtocolError(f"Invalid argument schema ({path or 'root'}, {error.validator})")
    return value
