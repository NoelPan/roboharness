"""Model replies and unified output contracts."""

import ast
from dataclasses import dataclass
import json
import re

from bridge.protocol import ProtocolError, TEXT, TOOL_BATCH_SCHEMA, ToolBatch, object_schema, strict_json, validate


class InvalidModelJSON(ProtocolError):
    pass


class InvalidModelToolCall(ProtocolError):
    def __init__(self, message: str, *, tool_calls: tuple[tuple[str, str], ...] = ()):
        super().__init__(message)
        self.tool_calls = tuple((str(cid), str(name)) for cid, name in tool_calls)


JSON_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*)\r?\n```", re.IGNORECASE | re.DOTALL)
EXIT_COMMANDS = ("exit", "quit", "退出")


VERDICT = {
    "anyOf": [
        object_schema({"status": {"enum": ["completed"]}, "message": TEXT}, ("status",)),
        object_schema({"status": {"enum": ["failed"]}, "message": TEXT}, ("status", "message")),
    ]
}
MAIN_OUTPUTS = {
    "tools": TOOL_BATCH_SCHEMA,
    "status": VERDICT,
}
MAIN_WIRE_SCHEMA = {
    "type": "object",
    "properties": {
        "tools": TOOL_BATCH_SCHEMA["properties"]["tools"],
        "status": {"enum": ["completed", "failed"]},
        "message": TEXT,
    },
    "additionalProperties": False,
}


RUN_PYTHON_ARGS_SCHEMA = object_schema(
    {"code": {"type": "string", "minLength": 1, "maxLength": 32768}},
    ("code",),
)
FINISH_ARGS_SCHEMA = object_schema(
    {"status": {"type": "string", "enum": ["completed", "failed"]}, "message": TEXT},
    ("status",),
)
NATIVE_CODE_TOOLS = (
    {
        "name": "run_python",
        "description": (
            "Execute a Python code cell in the task's persistent Python session. "
            "Can call pre-injected robo.* robot control APIs, np (NumPy), math, and geometry helpers "
            "(euler_to_rot/rot_to_euler/axis_angle_rot/align_tcp_rot), returning structured receipts, stdout, and observation images."
        ),
        "parameters": RUN_PYTHON_ARGS_SCHEMA,
    },
    {
        "name": "finish",
        "description": (
            "End the current task. Pass status=\"completed\" after visually verifying all task requirements are met "
            "(objects stably placed, no unintended grasp or drop); pass status=\"failed\" with a required message explaining why if it cannot be completed."
        ),
        "parameters": FINISH_ARGS_SCHEMA,
    },
)


@dataclass(frozen=True)
class NativeToolCall:
    id: str
    name: str
    arguments: dict
    raw_id: str | None = None
    thought_signature: str | None = None


@dataclass(frozen=True)
class Decision:
    batch: ToolBatch | None = None
    finish: dict | None = None
    code: str | None = None
    tool_call: NativeToolCall | None = None


@dataclass(frozen=True)
class Turn:
    batch: ToolBatch
    result: dict | None
    images: tuple = ()
    call_ids: tuple[int | None, ...] = ()
    code: str | None = None
    tool_call: NativeToolCall | None = None
    image_call_ids: tuple[int | None, ...] = ()


def decode(text):
    if not isinstance(text, str):
        raise ProtocolError("Structured output is missing or exceeds the length limit")
    text = text.strip().removeprefix("﻿").strip()
    if text.startswith("<think>"):
        _, close_tag, remainder = text.partition("</think>")
        if close_tag:
            text = remainder.strip()
    if len(text) > 32768:
        raise ProtocolError("Structured output is missing or exceeds the length limit")
    fenced = JSON_FENCE.fullmatch(text)
    if fenced:
        text = fenced[1]
    try:
        value = strict_json(text)
        json.dumps(value, allow_nan=False)
        return value
    except (ValueError, RecursionError) as exc:
        raise InvalidModelJSON("Model output could not be parsed as JSON") from exc


def validate_code_syntax(code: str) -> str:
    """Validate a raw Python code cell string passed to native tool `run_python`."""
    if not isinstance(code, str):
        raise InvalidModelToolCall("code argument must be a string")
    if not code.strip():
        raise InvalidModelToolCall("Code block cannot be empty")
    if len(code) > 32768:
        raise InvalidModelToolCall("Code exceeds the 32768-character limit")
    try:
        tree = ast.parse(code, filename="<cell>", mode="exec")
        compile(tree, "<cell>", "exec")
    except SyntaxError as exc:
        line_hint = f" (line {exc.lineno})" if exc.lineno else ""
        raise InvalidModelToolCall(f"Python syntax error: {exc.msg}{line_hint}") from exc
    if not tree.body:
        raise InvalidModelToolCall("Code block cannot be empty or contain only comments")
    return code


def validate_native_tool_call(
    call_id: str,
    name: str,
    raw_args: object,
    *,
    raw_id: str | None = None,
    thought_signature: str | None = None,
) -> Decision:
    """Validate one native tool call (`run_python` or `finish`) and convert it to a Decision."""
    call_id = str(call_id)
    name = str(name)
    calls = ((call_id, name),)
    if isinstance(raw_args, str):
        try:
            arguments = strict_json(raw_args)
        except (ValueError, RecursionError) as exc:
            raise InvalidModelToolCall(f"Arguments for tool `{name}` could not be parsed as JSON", tool_calls=calls) from exc
    else:
        arguments = raw_args
    if not isinstance(arguments, dict):
        raise InvalidModelToolCall(f"Arguments for tool `{name}` must be a JSON object", tool_calls=calls)
    arguments = dict(arguments)

    if name == "run_python":
        try:
            validate(arguments, RUN_PYTHON_ARGS_SCHEMA)
            code = validate_code_syntax(arguments["code"])
        except ProtocolError as exc:
            raise InvalidModelToolCall(str(exc), tool_calls=calls) from exc
        return Decision(
            code=code,
            tool_call=NativeToolCall(
                call_id,
                "run_python",
                {"code": code},
                raw_id=raw_id,
                thought_signature=thought_signature,
            ),
        )

    if name == "finish":
        if arguments.get("status") == "completed" and arguments.get("message") in (None, ""):
            arguments.pop("message", None)
        try:
            validate(arguments, VERDICT)
        except ProtocolError as exc:
            raise InvalidModelToolCall(str(exc), tool_calls=calls) from exc
        return Decision(
            finish=arguments,
            tool_call=NativeToolCall(
                call_id,
                "finish",
                arguments,
                raw_id=raw_id,
                thought_signature=thought_signature,
            ),
        )

    raise InvalidModelToolCall(f"Unknown native tool `{name}`; only run_python and finish are allowed", tool_calls=calls)
