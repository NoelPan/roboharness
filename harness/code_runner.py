"""Restricted persistent Python code executor and `robo` SDK for Code-as-Action mode."""

from __future__ import annotations

import ast
from collections.abc import Callable
from contextlib import nullcontext
import copy
from dataclasses import dataclass
import importlib
import io
import json
import math
import sys
import traceback
import types
from typing import Any
import weakref

import numpy as np

from bridge.protocol import (
    ActionCommand,
    BridgeControlFault,
    BridgeTaskTimeout,
    BridgeToolError,
    BridgeUserStop,
    MAX_CALLS,
    ProtocolError,
    ToolCall,
    compact,
    compact_pad_feedback,
    compact_tool_feedback,
    error_payload,
    round_positions,
    validate,
)

from .protocol import VERDICT


MAX_CELL_CALLS = MAX_CALLS
MAX_CELL_ACTIONS = 16
MAX_CELL_LINE_STEPS = 20_000
MAX_STDOUT_CHARS = 4_096

ALLOWED_IMPORTS = frozenset(
    {
        "collections",
        "copy",
        "functools",
        "itertools",
        "json",
        "math",
        "numpy",
        "re",
        "statistics",
    }
)
ALLOWED_EXACT_IMPORTS = ALLOWED_IMPORTS | frozenset({"numpy.linalg"})
_BLOCKED_NUMPY_ATTRS = frozenset(
    {
        "DataSource",
        "fromfile",
        "fromregex",
        "genfromtxt",
        "load",
        "loadtxt",
        "memmap",
        "recfromcsv",
        "recfromtxt",
        "save",
        "savetxt",
        "savez",
        "savez_compressed",
    }
)
_BLOCKED_IMPORT_NAMES = _BLOCKED_NUMPY_ATTRS | frozenset(
    {
        "builtins",
        "ctypes",
        "importlib",
        "io",
        "open",
        "os",
        "pathlib",
        "shutil",
        "subprocess",
        "sys",
    }
)
_BLOCKED_RUNTIME_ATTRS = frozenset({"tofile"})
_HARD_BRIDGE_EXCEPTIONS = (BridgeUserStop, BridgeTaskTimeout, BridgeControlFault)
_RUNNER_BY_API: weakref.WeakKeyDictionary[RobotAPI, CodeRunner] = weakref.WeakKeyDictionary()

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "ArithmeticError": ArithmeticError,
    "AssertionError": AssertionError,
    "Exception": Exception,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "LookupError": LookupError,
    "RuntimeError": RuntimeError,
    "StopIteration": StopIteration,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
}


class ToolExecutionError(RuntimeError):
    """Recoverable tool-level error raised when `check=True` (default) on a failed tool call."""

    def __init__(self, tool: str, result: dict):
        self.tool = tool
        self.result = result
        code = result.get("code", "tool_error")
        message = result.get("message", code)
        super().__init__(f"{tool} failed ({code}): {message}")


class _CellControlFlow(BaseException):
    """Un-catchable (by `except Exception`) control-flow signal inside a code cell."""


class _FinishSignal(_CellControlFlow):
    def __init__(self, verdict: dict):
        super().__init__("finish")
        self.verdict = verdict


class _WarningAbort(_CellControlFlow):
    def __init__(self, step_index: int, warnings: list[dict]):
        super().__init__("warning_abort")
        self.step_index = step_index
        self.warnings = warnings


class _GuidanceAbort(_CellControlFlow):
    def __init__(self, step_index: int):
        super().__init__("guidance_abort")
        self.step_index = step_index


class _CellLimitError(_CellControlFlow):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class _HardAbortSignal(_CellControlFlow):
    """Uncatchable (by `except Exception`) wrapper for hard bridge aborts inside a cell."""

    def __init__(self, exc: BaseException):
        super().__init__(str(exc))
        self.exc = exc


# --- Pure-math 3D geometry helpers (zero sim/mujoco dependency) ---


def euler_to_rot(euler_deg) -> np.ndarray:
    """Map [roll, pitch, yaw] degrees to rotation matrix Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    angles = np.asarray(euler_deg, dtype=float)
    if angles.shape != (3,) or not np.all(np.isfinite(angles)):
        raise ValueError("euler_deg must be a 3-element finite numeric vector")
    roll, pitch, yaw = np.deg2rad(angles)
    cr, cp, cy = np.cos((roll, pitch, yaw))
    sr, sp, sy = np.sin((roll, pitch, yaw))
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def rot_to_euler(rotation) -> list[float]:
    """Extract canonical [roll, pitch, yaw] degrees from a 3x3 rotation matrix."""
    R = np.asarray(rotation, dtype=float)
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        raise ValueError("rotation must be a 3x3 finite numeric matrix")
    cp = math.hypot(float(R[0, 0]), float(R[1, 0]))
    pitch = math.atan2(-float(R[2, 0]), cp)
    if cp < 1e-12:
        roll = 0.0
        yaw = math.atan2(-float(R[0, 1]), float(R[1, 1]))
    else:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return [round(math.degrees(a), 2) for a in (roll, pitch, yaw)]


def axis_angle_rot(axis, angle_deg: float) -> np.ndarray:
    """Rodrigues rotation matrix rotating right-handedly around `axis` by `angle_deg` degrees."""
    v = np.asarray(axis, dtype=float)
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError("axis must be a 3-element finite numeric vector")
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12:
        raise ValueError("axis cannot be a zero vector")
    x, y, z = (v / norm).tolist()
    rad = math.radians(float(angle_deg))
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)
    return np.eye(3) + math.sin(rad) * cross + 2.0 * (math.sin(rad / 2.0) ** 2) * (cross @ cross)


def align_tcp_rot(
    approach_world,
    closing_world,
    approach_axis_tcp=(0.0, 0.0, 1.0),
    closing_axis_tcp=(0.0, 1.0, 0.0),
) -> np.ndarray:
    """Build 3x3 world-from-TCP rotation aligning `approach_axis_tcp` -> `approach_world`
    and orthogonalized `closing_axis_tcp` -> `closing_world`."""
    a_w = np.asarray(approach_world, dtype=float)
    c_w = np.asarray(closing_world, dtype=float)
    a_t = np.asarray(approach_axis_tcp, dtype=float)
    c_t = np.asarray(closing_axis_tcp, dtype=float)
    for name, vec in (
        ("approach_world", a_w),
        ("closing_world", c_w),
        ("approach_axis_tcp", a_t),
        ("closing_axis_tcp", c_t),
    ):
        if vec.shape != (3,) or not np.all(np.isfinite(vec)):
            raise ValueError(f"{name} must be a 3-element finite numeric vector")

    def _orthonormal_basis(primary: np.ndarray, secondary: np.ndarray, label: str) -> np.ndarray:
        p_norm = float(np.linalg.norm(primary))
        if p_norm <= 1e-9:
            raise ValueError(f"{label} primary axis cannot be a zero vector")
        e1 = primary / p_norm
        proj = secondary - float(np.dot(secondary, e1)) * e1
        s_norm = float(np.linalg.norm(proj))
        if s_norm <= 1e-9:
            raise ValueError(f"{label} approach and closing axes are nearly collinear; cannot form an orthonormal basis")
        e2 = proj / s_norm
        e3 = np.cross(e1, e2)
        return np.column_stack((e1, e2, e3))

    B_world = _orthonormal_basis(a_w, c_w, "World frame")
    B_tcp = _orthonormal_basis(a_t, c_t, "TCP frame")
    return B_world @ B_tcp.T


def _to_plain(value: Any) -> Any:
    """Convert numpy arrays / scalars and tuples into plain JSON-serializable Python values."""
    if isinstance(value, np.ndarray):
        return [_to_plain(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    return value


def _normalize_measure_points(points) -> list[dict]:
    if points is None:
        return []
    raw = _to_plain(points)
    if not isinstance(raw, list):
        raise ValueError("points must be a list")
    normalized: list[dict] = []
    for item in raw:
        if isinstance(item, dict):
            normalized.append(item)
        elif isinstance(item, list) and len(item) == 2 and all(isinstance(v, (int, float)) for v in item):
            normalized.append({"xy": [float(item[0]), float(item[1])]})
        else:
            raise ValueError("Each item in points must be {'xy':[x,y], 'label'?} or [x, y]")
    return normalized


def _normalize_measure_vectors(vectors) -> list[dict]:
    if vectors is None:
        return []
    raw = _to_plain(vectors)
    if not isinstance(raw, list):
        raise ValueError("vectors must be a list")
    normalized: list[dict] = []
    for item in raw:
        if isinstance(item, dict):
            normalized.append(item)
        elif (
            isinstance(item, list)
            and len(item) == 2
            and all(isinstance(pt, list) and len(pt) == 2 for pt in item)
        ):
            normalized.append(
                {
                    "point1": [float(item[0][0]), float(item[0][1])],
                    "point2": [float(item[1][0]), float(item[1][1])],
                }
            )
        else:
            raise ValueError("Each item in vectors must be {'point1':[x1,y1], 'point2':[x2,y2], 'label'?} or ([x1,y1],[x2,y2])")
    return normalized


class _SafeModuleProxy:
    """Read-only proxy exposing only vetted non-private, non-I/O members of an allowed module."""

    __slots__ = ("_name", "_members")

    def __init__(self, name: str, members: dict[str, Any]):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_members", dict(members))

    def __getattr__(self, item: str) -> Any:
        members = object.__getattribute__(self, "_members")
        if item in members:
            return members[item]
        name = object.__getattribute__(self, "_name")
        raise AttributeError(f"Module `{name}` does not allow or contain attribute `{item}`")

    def __setattr__(self, _name: str, _value: Any) -> None:
        raise AttributeError("Sandboxed module is read-only")

    def __delattr__(self, _name: str) -> None:
        raise AttributeError("Sandboxed module is read-only")

    def __dir__(self) -> list[str]:
        return sorted(object.__getattribute__(self, "_members"))

    def __repr__(self) -> str:
        return f"<safe-module {object.__getattribute__(self, '_name')!r}>"


def _build_safe_module_proxy(module_name: str, *, extra_blocked: frozenset[str] = frozenset()) -> _SafeModuleProxy:
    raw_mod = importlib.import_module(module_name)
    blocked = _BLOCKED_IMPORT_NAMES | extra_blocked
    members: dict[str, Any] = {}
    for attr_name in dir(raw_mod):
        if attr_name.startswith("_") or attr_name in blocked:
            continue
        try:
            attr_val = getattr(raw_mod, attr_name)
        except Exception:
            continue
        if isinstance(attr_val, types.ModuleType):
            continue
        members[attr_name] = attr_val
    return _SafeModuleProxy(module_name, members)


def _init_safe_modules() -> dict[str, _SafeModuleProxy]:
    proxies: dict[str, _SafeModuleProxy] = {}
    for mod_name in sorted(ALLOWED_IMPORTS):
        if mod_name == "numpy":
            continue
        proxies[mod_name] = _build_safe_module_proxy(mod_name)
    np_linalg_proxy = _build_safe_module_proxy("numpy.linalg")
    np_proxy = _build_safe_module_proxy("numpy", extra_blocked=_BLOCKED_NUMPY_ATTRS)
    object.__getattribute__(np_proxy, "_members")["linalg"] = np_linalg_proxy
    proxies["numpy"] = np_proxy
    proxies["numpy.linalg"] = np_linalg_proxy
    return proxies


_SAFE_MODULES: dict[str, _SafeModuleProxy] = _init_safe_modules()


def _safe_import(name: str, globals_dict=None, locals_dict=None, fromlist=(), level: int = 0):
    del globals_dict, locals_dict
    if level != 0:
        raise ImportError("Sandbox forbids relative imports")
    if name not in ALLOWED_EXACT_IMPORTS:
        raise ImportError(
            f"Sandbox forbids importing `{name}` (allowed: {', '.join(sorted(ALLOWED_EXACT_IMPORTS))})"
        )
    if fromlist:
        for item in fromlist:
            if not isinstance(item, str) or item.startswith("_") or item in _BLOCKED_IMPORT_NAMES:
                raise ImportError(f"Sandbox forbids importing `{item}` from `{name}`")
        return _SAFE_MODULES[name]
    root = name.split(".", 1)[0]
    return _SAFE_MODULES[root]


def _validate_ast_safety(tree: ast.AST) -> None:
    """Reject unsafe imports, bare except, private/dunder escapes, and file I/O before execution."""
    allowed_hint = ", ".join(sorted(ALLOWED_EXACT_IMPORTS))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_EXACT_IMPORTS:
                    raise ValueError(
                        f"Security restriction: importing `{alias.name}` is forbidden (allowed: {allowed_hint})"
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise ValueError("Security restriction: relative imports are forbidden")
            if node.module not in ALLOWED_EXACT_IMPORTS:
                raise ValueError(
                    f"Security restriction: importing `{node.module}` is forbidden (allowed: {allowed_hint})"
                )
            for alias in node.names:
                if alias.name == "*":
                    raise ValueError(f"Security restriction: wildcard import `from {node.module} import *` is forbidden")
                if alias.name.startswith("_") or alias.name in _BLOCKED_IMPORT_NAMES:
                    raise ValueError(f"Security restriction: importing `{alias.name}` from `{node.module}` is forbidden")
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                raise ValueError("Security restriction: bare `except:` is forbidden (catch `ToolExecutionError` or a specific exception type)")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                raise ValueError(f"Security restriction: accessing dunder attribute `{node.attr}` is forbidden")
            if node.attr.startswith("_"):
                raise ValueError(f"Security restriction: accessing private attribute `{node.attr}` is forbidden")
            if node.attr in _BLOCKED_RUNTIME_ATTRS:
                raise ValueError(f"Security restriction: calling file I/O attribute `{node.attr}` is forbidden")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id.endswith("__"):
                raise ValueError(f"Security restriction: directly accessing builtin symbol `{node.id}` is forbidden")


@dataclass(frozen=True)
class ParallelActionSpec:
    """Declarative action entry created by `robo.move_cmd(...)` / `robo.grip_cmd(...)` for `robo.parallel(...)`."""

    tool: str
    arguments: dict


@dataclass
class CellExecutionResult:
    """Outcome of running one Python code cell."""

    result: dict
    images: tuple[bytes, ...]
    executed_tools: list[dict]
    call_ids: tuple[int | None, ...]
    finish: dict | None = None
    image_call_ids: tuple[int | None, ...] = ()


class _ActiveCellState:
    """Per-cell execution state, tool call ledger, and snapshot lifecycle."""

    def __init__(
        self,
        dispatcher,
        context: dict,
        batch_id: int,
        *,
        before_step: Callable[[], bool] | None = None,
        max_calls: int = MAX_CELL_CALLS,
        max_actions: int = MAX_CELL_ACTIONS,
        allowed_tools: frozenset[str] | None = None,
    ):
        self.dispatcher = dispatcher
        self.bridge = dispatcher.bridge
        self.context = context
        self.batch_id = batch_id
        self.before_step = before_step
        self.max_calls = max_calls
        self.max_actions = max_actions
        self.allowed_tools = allowed_tools

        self.step_seq = 0
        self.cell_calls = 0
        self.cell_actions = 0
        self.executed_tools: list[dict] = []
        self.call_ids: list[int | None] = []
        self.feedback: list[dict] = []
        self.moved_arms: dict[str, dict] = {}
        self.images: list[bytes] = []
        self.image_call_ids: list[int | None] = []
        self.warnings: list[dict] = []
        self._snapshot_open = False
        self._snapshot_step = 0

    def _arm_key(self, args: dict) -> str:
        if args.get("arm"):
            return str(args["arm"])
        suite = getattr(self.dispatcher, "suite", None)
        static_info = getattr(suite, "static_info", None) if suite is not None else None
        arms = (static_info or {}).get("arms")
        if isinstance(arms, dict) and len(arms) == 1:
            return str(next(iter(arms)))
        if isinstance(arms, list) and len(arms) == 1:
            return str(arms[0])
        return "default"

    def _record_motion_state(self, tool_name: str, args: dict, raw_payload: dict) -> None:
        if tool_name not in ("move", "grip") or not isinstance(raw_payload, dict):
            return
        raw_q = round_positions(raw_payload)
        executed = raw_q.get("executed", "full")
        if (
            executed == "none"
            and not isinstance(raw_q.get("actual"), dict)
            and raw_q.get("measured_opening_m") is None
        ):
            return
        entry = self.moved_arms.setdefault(self._arm_key(args), {})
        if tool_name == "move":
            if executed != "none":
                entry["moves"] = entry.get("moves", 0) + 1
            if isinstance(raw_q.get("actual"), dict):
                entry["tcp"] = raw_q["actual"]
            if "contact" in raw_q:
                contact = compact_pad_feedback(raw_q["contact"])
                entry["contact"] = contact
                if contact == "no_contact":
                    entry.pop("drive_target_opening_m", None)
        elif tool_name == "grip":
            if executed != "none":
                entry["grips"] = entry.get("grips", 0) + 1
            if raw_q.get("measured_opening_m") is not None:
                entry["opening_m"] = raw_q["measured_opening_m"]
            if "contact" in raw_q:
                entry["contact"] = compact_pad_feedback(raw_q["contact"])
            drive = raw_q.get("drive_target_opening_m")
            if (
                drive is not None
                and raw_q.get("measured_opening_m") is not None
                and abs(drive - raw_q["measured_opening_m"]) > 0.002
            ):
                entry["drive_target_opening_m"] = drive
            else:
                entry.pop("drive_target_opening_m", None)

    @staticmethod
    def _should_keep_in_feedback(tool_name: str, details: dict) -> bool:
        if tool_name == "move":
            return not (
                details.get("status") == "ok"
                and details.get("reached", True)
                and not details.get("approximate")
                and not details.get("note")
            )
        if tool_name == "grip":
            return not (
                details.get("status") in ("ok", "reached_opening", "contact_limited")
                and not details.get("note")
            )
        return True

    def ensure_not_interrupted(self, *, next_step_index: int) -> None:
        try:
            self.bridge.check_abort()
        except _HARD_BRIDGE_EXCEPTIONS as exc:
            raise _HardAbortSignal(exc) from exc
        if self.before_step is not None and self.before_step():
            raise _GuidanceAbort(next_step_index)

    def _open_shared_snapshot(self, step: int) -> None:
        if not self._snapshot_open:
            try:
                self.bridge.begin_step(self.batch_id, step, shared_snapshot=True)
            except _HARD_BRIDGE_EXCEPTIONS as exc:
                raise _HardAbortSignal(exc) from exc
            self._snapshot_open = True
            self._snapshot_step = step

    def close_shared_snapshot(self, *, wrap_hard_abort: bool = True) -> None:
        if self._snapshot_open:
            self._snapshot_open = False
            try:
                self.bridge.end_step()
            except _HARD_BRIDGE_EXCEPTIONS as exc:
                if wrap_hard_abort:
                    raise _HardAbortSignal(exc) from exc
                raise

    def _consume_budget(self, call_count: int, action_count: int) -> None:
        if self.cell_calls + call_count > self.max_calls:
            raise _CellLimitError(
                "cell_call_limit",
                f"Exceeded per-turn tool call limit ({self.max_calls}); split across turns",
            )
        if self.cell_actions + action_count > self.max_actions:
            raise _CellLimitError(
                "cell_action_limit",
                f"Exceeded per-turn robot action limit ({self.max_actions}); observe before continuing",
            )
        self.cell_calls += call_count
        self.cell_actions += action_count

    def _record_warnings(self, incoming: list[dict], step_index: int) -> None:
        new_warnings: list[dict] = []
        for w in incoming:
            if w not in self.warnings:
                self.warnings.append(w)
            if w not in new_warnings:
                new_warnings.append(w)
        if new_warnings:
            raise _WarningAbort(step_index, list(self.warnings))

    def run_single(
        self,
        tool_name: str,
        raw_args: dict,
        *,
        check: bool = True,
        attach_images: bool = True,
    ) -> dict:
        if self.allowed_tools is not None and tool_name not in self.allowed_tools:
            raise BridgeToolError("tool_not_allowed", f"Tool `{tool_name}` is not allowed in the current mode")
        if tool_name not in self.dispatcher.specs:
            raise ValueError(f"Tool is not enabled or registered: {tool_name}")

        args = round_positions(_to_plain(raw_args))
        is_action = tool_name in ("move", "grip")
        is_obs_snapshot = tool_name in ("show", "locate")
        is_local = tool_name in ("update_plan", "edit_skill")

        step_index = self._snapshot_step if (is_obs_snapshot and self._snapshot_open) else self.step_seq
        self.ensure_not_interrupted(next_step_index=step_index)
        self._consume_budget(1, 1 if is_action else 0)

        if is_obs_snapshot:
            if not self._snapshot_open:
                step_index = self.step_seq
                self.step_seq += 1
                self._open_shared_snapshot(step_index)
        else:
            self.close_shared_snapshot()
            step_index = self.step_seq
            self.step_seq += 1

        call = ToolCall(
            self.dispatcher.next_call_id(),
            tool_name,
            args,
            batch_id=self.batch_id,
            step=step_index,
        )
        self.executed_tools.append({"name": tool_name, "arguments": args, "steps": step_index})
        self.call_ids.append(call.call_id)

        step_warnings: list[dict] = []
        step_context = {**self.context, "_step_warnings": step_warnings}
        opened_local_step = not is_obs_snapshot and not is_local
        if opened_local_step:
            try:
                self.bridge.begin_step(self.batch_id, step_index, shared_snapshot=False)
            except _HARD_BRIDGE_EXCEPTIONS as exc:
                raise _HardAbortSignal(exc) from exc
        in_flight_exc: BaseException | None = None
        try:
            res_payload, res_images = self.dispatcher.dispatch(call, step_context)
            if tool_name == "update_plan" and "plan" in step_context:
                self.context["plan"] = step_context["plan"]
        except _HARD_BRIDGE_EXCEPTIONS as exc:
            in_flight_exc = exc
            raise _HardAbortSignal(exc) from exc
        except BaseException as exc:
            in_flight_exc = exc
            raise
        finally:
            if opened_local_step and not isinstance(in_flight_exc, (*_HARD_BRIDGE_EXCEPTIONS, KeyboardInterrupt)):
                try:
                    self.bridge.end_step()
                except _HARD_BRIDGE_EXCEPTIONS as exc:
                    if in_flight_exc is None:
                        raise _HardAbortSignal(exc) from exc
                except Exception:
                    if in_flight_exc is None:
                        raise

        self._record_motion_state(tool_name, args, res_payload)
        details = compact_tool_feedback(tool_name, round_positions(res_payload))
        if "warnings" in details:
            for w in details.pop("warnings"):
                if w not in step_warnings:
                    step_warnings.append(w)

        report = {"call_id": call.call_id, "step": step_index, "name": tool_name, **copy.deepcopy(details)}
        if "arm" in args:
            report["arm"] = args["arm"]
        if self._should_keep_in_feedback(tool_name, details):
            self.feedback.append(report)
        if tool_name == "locate":
            self.dispatcher.events.locate_receipt(call.call_id, report)
        if attach_images and res_images:
            self.images.extend(res_images)
            self.image_call_ids.extend([call.call_id] * len(res_images))

        if step_warnings:
            self._record_warnings(step_warnings, step_index)

        if check and details.get("status") == "error":
            raise ToolExecutionError(tool_name, copy.deepcopy(report))
        sdk_details = copy.deepcopy(details)
        if tool_name == "move" and isinstance(res_payload, dict) and "contact" in res_payload and "contact" not in sdk_details:
            sdk_details["contact"] = compact_pad_feedback(round_positions(res_payload["contact"]))
        return sdk_details

    def run_parallel_actions(
        self,
        specs: list[ParallelActionSpec],
        *,
        check: bool = True,
    ) -> list[dict]:
        if not specs:
            raise ValueError("robo.parallel requires at least one action command")
        if self.allowed_tools is not None:
            for item in specs:
                if not isinstance(item, ParallelActionSpec):
                    raise TypeError("robo.parallel only accepts robo.move_cmd(...) or robo.grip_cmd(...)")
                if item.tool not in self.allowed_tools:
                    raise BridgeToolError("tool_not_allowed", f"Tool `{item.tool}` is not allowed in the current mode")
        self.close_shared_snapshot()
        step_index = self.step_seq
        self.ensure_not_interrupted(next_step_index=step_index)
        self._consume_budget(len(specs), len(specs))

        # Validate every action before sending any command to the robot
        seen_keys: set[tuple[Any, str]] = set()
        prepared: list[tuple[str, dict]] = []
        for item in specs:
            if not isinstance(item, ParallelActionSpec):
                raise TypeError("robo.parallel only accepts robo.move_cmd(...) or robo.grip_cmd(...)")
            if item.tool not in ("move", "grip") or item.tool not in self.dispatcher.specs:
                raise ValueError(f"Unsupported parallel action tool: {item.tool}")
            args = round_positions(_to_plain(item.arguments))
            validate(args, self.dispatcher.specs[item.tool].schema)
            key = (args.get("arm"), item.tool)
            if key in seen_keys:
                raise BridgeToolError("conflicting_actions", "Duplicate action of the same type for the same arm in one parallel step")
            seen_keys.add(key)
            prepared.append((item.tool, args))

        self.step_seq += 1
        calls: list[ToolCall] = []
        commands: list[ActionCommand] = []
        for tool_name, args in prepared:
            call = ToolCall(
                self.dispatcher.next_call_id(),
                tool_name,
                args,
                batch_id=self.batch_id,
                step=step_index,
            )
            calls.append(call)
            self.executed_tools.append({"name": tool_name, "arguments": args, "steps": step_index})
            self.call_ids.append(call.call_id)
            self.dispatcher.calls += 1
            self.dispatcher.events.tool_call(call.call_id, step_index, tool_name, args, batch_id=self.batch_id)
            commands.append(ActionCommand(call.call_id, tool_name, args, batch_id=self.batch_id, step=step_index))

        try:
            self.bridge.begin_step(self.batch_id, step_index, shared_snapshot=False)
        except _HARD_BRIDGE_EXCEPTIONS as exc:
            raise _HardAbortSignal(exc) from exc
        in_flight_exc: BaseException | None = None
        try:
            action_results = self.bridge.execute_actions(
                commands,
                batch_id=self.batch_id,
                step=step_index,
                task_id=self.dispatcher._bridge_task_id(self.context),
            )
        except (*_HARD_BRIDGE_EXCEPTIONS, KeyboardInterrupt) as exc:
            for call in calls:
                self.dispatcher.events.warn_tool_error(
                    call.call_id, call.name, error_payload(type(exc).__name__, str(exc) or "用户中断")
                )
            in_flight_exc = exc
            if isinstance(exc, _HARD_BRIDGE_EXCEPTIONS):
                raise _HardAbortSignal(exc) from exc
            raise
        except BaseException as exc:
            in_flight_exc = exc
            raise
        finally:
            if not isinstance(in_flight_exc, (*_HARD_BRIDGE_EXCEPTIONS, KeyboardInterrupt)):
                try:
                    self.bridge.end_step()
                except _HARD_BRIDGE_EXCEPTIONS as exc:
                    if in_flight_exc is None:
                        raise _HardAbortSignal(exc) from exc
                except Exception:
                    if in_flight_exc is None:
                        raise

        step_warnings: list[dict] = []
        outputs: list[dict] = []
        first_error: dict | None = None
        for call, tool_result in zip(calls, action_results):
            if tool_result.payload.get("executed", "full") != "none":
                self.dispatcher.actions += 1
            item_warnings = list(tool_result.warnings)
            payload_warnings = (
                tool_result.payload.get("warnings") if isinstance(tool_result.payload, dict) else None
            )
            if isinstance(payload_warnings, list):
                for w in payload_warnings:
                    if w not in item_warnings:
                        item_warnings.append(w)
            if item_warnings:
                step_warnings.extend(item_warnings)
            self.dispatcher.events.tool_result(
                call.call_id,
                call.name,
                tool_result.payload,
                image_count=len(tool_result.images),
                warnings=tuple(item_warnings),
            )
            self._record_motion_state(call.name, call.arguments, tool_result.payload)
            details = compact_tool_feedback(call.name, round_positions(tool_result.payload))
            if "warnings" in details:
                for w in details.pop("warnings"):
                    if w not in step_warnings:
                        step_warnings.append(w)
            report = {"call_id": call.call_id, "step": step_index, "name": call.name, **copy.deepcopy(details)}
            if "arm" in call.arguments:
                report["arm"] = call.arguments["arm"]
            if self._should_keep_in_feedback(call.name, details):
                self.feedback.append(report)
            if tool_result.images:
                self.images.extend(tool_result.images)
                self.image_call_ids.extend([call.call_id] * len(tool_result.images))
            if first_error is None and details.get("status") == "error":
                first_error = report
            sdk_details = copy.deepcopy(details)
            if (
                call.name == "move"
                and isinstance(tool_result.payload, dict)
                and "contact" in tool_result.payload
                and "contact" not in sdk_details
            ):
                sdk_details["contact"] = compact_pad_feedback(round_positions(tool_result.payload["contact"]))
            outputs.append(sdk_details)

        if step_warnings:
            self._record_warnings(step_warnings, step_index)
        if check and first_error is not None:
            raise ToolExecutionError(first_error["name"], copy.deepcopy(first_error))
        return outputs


class RobotAPI:
    """User-facing `robo` object injected into the persistent Python session."""

    __slots__ = ("__weakref__",)

    def __init__(self, runner: CodeRunner):
        _RUNNER_BY_API[self] = runner

    def _cell(self) -> _ActiveCellState:
        runner = _RUNNER_BY_API.get(self)
        cell = runner._active_cell if runner is not None else None
        if cell is None:
            raise RuntimeError("robo API can only be called inside an active code execution turn")
        return cell

    @property
    def static_info(self) -> dict:
        runner = _RUNNER_BY_API.get(self)
        return copy.deepcopy(runner.static_info) if runner is not None else {}

    def show(self, camera: str | None = None, *, grid: bool = False, check: bool = True) -> dict:
        args: dict[str, Any] = {}
        if camera is not None:
            args["camera"] = camera
        if grid:
            args["grid"] = True
        return self._cell().run_single("show", args, check=check, attach_images=True)

    def locate(self, query: str, camera: str | None = None, *, check: bool = True) -> dict:
        args: dict[str, Any] = {"query": query}
        if camera is not None:
            args["camera"] = camera
        return self._cell().run_single("locate", args, check=check, attach_images=False)

    def _build_move_args(
        self,
        *,
        arm: str | None = None,
        position_m=None,
        relative_translation=None,
        euler_deg=None,
        relative_rotation=None,
        path: str | None = None,
        speed_scale: float | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {}
        if arm is not None:
            args["arm"] = arm
        if position_m is not None:
            args["position_m"] = _to_plain(position_m)
        if relative_translation is not None:
            args["relative_translation"] = _to_plain(relative_translation)
        if euler_deg is not None:
            args["euler_deg"] = _to_plain(euler_deg)
        if relative_rotation is not None:
            args["relative_rotation"] = _to_plain(relative_rotation)
        if path is not None:
            args["path"] = path
        if speed_scale is not None:
            args["speed_scale"] = float(speed_scale)
        return args

    def move_cmd(
        self,
        arm: str | None = None,
        *,
        position_m=None,
        relative_translation=None,
        euler_deg=None,
        relative_rotation=None,
        path: str | None = None,
        speed_scale: float | None = None,
    ) -> ParallelActionSpec:
        return ParallelActionSpec(
            "move",
            self._build_move_args(
                arm=arm,
                position_m=position_m,
                relative_translation=relative_translation,
                euler_deg=euler_deg,
                relative_rotation=relative_rotation,
                path=path,
                speed_scale=speed_scale,
            ),
        )

    def move(
        self,
        arm: str | None = None,
        *,
        position_m=None,
        relative_translation=None,
        euler_deg=None,
        relative_rotation=None,
        path: str | None = None,
        speed_scale: float | None = None,
        check: bool = True,
    ) -> dict:
        args = self._build_move_args(
            arm=arm,
            position_m=position_m,
            relative_translation=relative_translation,
            euler_deg=euler_deg,
            relative_rotation=relative_rotation,
            path=path,
            speed_scale=speed_scale,
        )
        return self._cell().run_single("move", args, check=check, attach_images=False)

    def _build_grip_args(self, first=None, second=None, *, arm: str | None = None, opening_m=None) -> dict[str, Any]:
        # Tolerate both grip(opening_m=0.04, arm="left"), grip(0.04, arm="left"), and grip("left", 0.04).
        if first is not None:
            if isinstance(first, str):
                if arm is not None:
                    raise TypeError("grip received duplicate `arm` argument")
                arm = first
                if second is not None:
                    if opening_m is not None:
                        raise TypeError("grip received duplicate `opening_m` argument")
                    opening_m = second
            else:
                if opening_m is not None:
                    raise TypeError("grip received duplicate `opening_m` argument")
                opening_m = first
                if second is not None:
                    if arm is not None:
                        raise TypeError("grip received duplicate `arm` argument")
                    arm = second
        if opening_m is None:
            raise TypeError("grip missing required argument `opening_m`")
        args: dict[str, Any] = {"opening_m": float(_to_plain(opening_m))}
        if arm is not None:
            args["arm"] = arm
        return args

    def grip_cmd(self, first=None, second=None, *, arm: str | None = None, opening_m=None) -> ParallelActionSpec:
        return ParallelActionSpec("grip", self._build_grip_args(first, second, arm=arm, opening_m=opening_m))

    def grip(
        self,
        first=None,
        second=None,
        *,
        arm: str | None = None,
        opening_m=None,
        check: bool = True,
    ) -> dict:
        args = self._build_grip_args(first, second, arm=arm, opening_m=opening_m)
        return self._cell().run_single("grip", args, check=check, attach_images=False)

    def parallel(self, *commands: ParallelActionSpec, check: bool = True) -> list[dict]:
        return self._cell().run_parallel_actions(list(commands), check=check)

    def measure(
        self,
        points=None,
        vectors=None,
        *,
        camera: str | None = None,
        annotate: bool = False,
        check: bool = True,
    ) -> dict:
        args: dict[str, Any] = {"annotate": bool(annotate)}
        if camera is not None:
            args["camera"] = camera
        norm_points = _normalize_measure_points(points)
        norm_vectors = _normalize_measure_vectors(vectors)
        if norm_points:
            args["points"] = norm_points
        if norm_vectors:
            args["vectors"] = norm_vectors
        return self._cell().run_single("measure", args, check=check, attach_images=bool(annotate))

    def wait(self, seconds: float, *, check: bool = True) -> dict:
        return self._cell().run_single("wait", {"seconds": float(_to_plain(seconds))}, check=check, attach_images=False)

    def get_info(self, scope: str = "state", *, check: bool = True) -> dict:
        return self._cell().run_single("get_info", {"scope": scope}, check=check, attach_images=False)

    def update_plan(self, items: list[dict], *, check: bool = True) -> dict:
        return self._cell().run_single("update_plan", {"items": _to_plain(items)}, check=check, attach_images=False)

    def edit_skill(
        self,
        operation: str,
        name: str,
        content: str | None = None,
        *,
        check: bool = True,
    ) -> dict:
        args: dict[str, Any] = {"operation": operation, "name": name}
        if content is not None:
            args["content"] = content
        return self._cell().run_single("edit_skill", args, check=check, attach_images=False)

    def finish(self, status: str = "completed", message: str | None = None) -> None:
        cell = self._cell()
        cell.ensure_not_interrupted(next_step_index=cell.step_seq)
        verdict: dict[str, Any] = {"status": status}
        if message is not None and not (status == "completed" and message == ""):
            verdict["message"] = message
        validate(verdict, VERDICT)
        raise _FinishSignal(verdict)


class CodeRunner:
    """Persistent per-task Python execution session over a `ToolDispatcher`."""

    def __init__(
        self,
        dispatcher,
        static_info: dict | None = None,
        *,
        max_calls: int = MAX_CELL_CALLS,
        max_actions: int = MAX_CELL_ACTIONS,
        max_line_steps: int = MAX_CELL_LINE_STEPS,
        allowed_tools: frozenset[str] | None = None,
    ):
        self.dispatcher = dispatcher
        self.static_info = round_positions(static_info or {})
        self.max_calls = max_calls
        self.max_actions = max_actions
        self.max_line_steps = max_line_steps
        self.allowed_tools = frozenset(allowed_tools) if allowed_tools is not None else None
        self._active_cell: _ActiveCellState | None = None
        self._stdout_buf: io.StringIO | None = None
        self.robo = RobotAPI(self)

        builtins_map = dict(_SAFE_BUILTINS)
        builtins_map["__import__"] = _safe_import
        builtins_map["print"] = self._captured_print

        self.namespace: dict[str, Any] = {
            "__builtins__": builtins_map,
            "robo": self.robo,
            "np": _SAFE_MODULES["numpy"],
            "math": _SAFE_MODULES["math"],
            "json": _SAFE_MODULES["json"],
            "euler_to_rot": euler_to_rot,
            "rot_to_euler": rot_to_euler,
            "axis_angle_rot": axis_angle_rot,
            "align_tcp_rot": self._make_align_tcp_rot(),
            "ToolExecutionError": ToolExecutionError,
        }
        self._core_namespace: dict[str, Any] = dict(self.namespace)

    def _resolve_tcp_axes(self, arm: str | None = None) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        arms = self.static_info.get("arms")
        if isinstance(arms, dict) and arms:
            if arm is not None:
                spec = arms.get(arm)
                if not isinstance(spec, dict):
                    raise ValueError(f"Unknown arm: {arm}")
                if "approach_axis_tcp" in spec and "closing_axis_tcp" in spec:
                    return tuple(spec["approach_axis_tcp"]), tuple(spec["closing_axis_tcp"])
            else:
                axis_pairs: list[tuple[tuple[float, ...], tuple[float, ...]]] = []
                for spec in arms.values():
                    if isinstance(spec, dict) and "approach_axis_tcp" in spec and "closing_axis_tcp" in spec:
                        axis_pairs.append(
                            (tuple(float(x) for x in spec["approach_axis_tcp"]), tuple(float(x) for x in spec["closing_axis_tcp"]))
                        )
                if axis_pairs:
                    first = axis_pairs[0]
                    if all(pair == first for pair in axis_pairs[1:]):
                        return first[0], first[1]
                    raise ValueError("Heterogeneous dual-arm TCP axes; pass `arm=` or specify `approach_axis_tcp` / `closing_axis_tcp` explicitly")
        return (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)

    def _make_align_tcp_rot(self):
        def _bound_align_tcp_rot(
            approach_world,
            closing_world,
            approach_axis_tcp=None,
            closing_axis_tcp=None,
            *,
            arm: str | None = None,
        ) -> np.ndarray:
            if approach_axis_tcp is None or closing_axis_tcp is None:
                default_approach, default_closing = self._resolve_tcp_axes(arm=arm)
                if approach_axis_tcp is None:
                    approach_axis_tcp = default_approach
                if closing_axis_tcp is None:
                    closing_axis_tcp = default_closing
            return align_tcp_rot(
                approach_world,
                closing_world,
                approach_axis_tcp=approach_axis_tcp,
                closing_axis_tcp=closing_axis_tcp,
            )

        return _bound_align_tcp_rot

    def _captured_print(self, *args, sep: str = " ", end: str = "\n", **_kwargs) -> None:
        buf = self._stdout_buf
        if buf is None:
            return
        text = sep.join(str(a) for a in args) + end
        if buf.tell() < MAX_STDOUT_CHARS:
            remaining = MAX_STDOUT_CHARS - buf.tell()
            buf.write(text[:remaining])
            if len(text) > remaining:
                buf.write("\n...[stdout truncated]")

    def execute_cell(
        self,
        code: str,
        batch_id: int,
        context: dict,
        *,
        before_step: Callable[[], bool] | None = None,
    ) -> CellExecutionResult:
        self.dispatcher.bridge.check_abort()
        cell_filename = f"<cell-{batch_id}>"
        try:
            tree = ast.parse(code, filename=cell_filename, mode="exec")
            _validate_ast_safety(tree)
            compiled = compile(tree, cell_filename, "exec")
        except (SyntaxError, ValueError) as exc:
            err = error_payload("invalid_code", str(exc))
            self.dispatcher.events.warn("invalid_code", f"batch={batch_id} · {exc}")
            return CellExecutionResult(result=err, images=(), executed_tools=[], call_ids=())

        events = self.dispatcher.events
        if hasattr(events, "code_cell"):
            events.code_cell(batch_id, code)

        cell = _ActiveCellState(
            self.dispatcher,
            context,
            batch_id,
            before_step=before_step,
            max_calls=self.max_calls,
            max_actions=self.max_actions,
            allowed_tools=self.allowed_tools,
        )
        stdout_buf = io.StringIO()
        self._active_cell = cell
        self._stdout_buf = stdout_buf

        line_steps = 0

        def _trace_lines(frame, event, _arg):
            nonlocal line_steps
            if not frame.f_code.co_filename.startswith("<cell-"):
                return None
            if event == "line":
                line_steps += 1
                if line_steps > self.max_line_steps:
                    raise _CellLimitError(
                        "cell_step_limit",
                        f"Exceeded per-turn executed line limit ({self.max_line_steps}); possible infinite loop",
                    )
            return _trace_lines

        self.namespace.update(self._core_namespace)
        prev_trace = sys.gettrace()
        finish_verdict: dict | None = None
        outcome: dict | None = None
        hard_exc: BaseException | None = None
        cell_scope = events.in_code_cell() if hasattr(events, "in_code_cell") else nullcontext()

        try:
            with cell_scope:
                sys.settrace(_trace_lines)
                try:
                    exec(compiled, self.namespace, self.namespace)
                finally:
                    sys.settrace(prev_trace)
        except _FinishSignal as sig:
            finish_verdict = sig.verdict
            outcome = {"status": "ok", "finish": sig.verdict}
        except _WarningAbort as warn_abort:
            outcome = {
                "status": "warning",
                "warnings": warn_abort.warnings,
                "stopped_at_step": warn_abort.step_index,
            }
        except _GuidanceAbort as guide_abort:
            outcome = {
                "status": "warning",
                "code": "user_guidance",
                "stopped_at_step": guide_abort.step_index,
                "message": "Received user guidance; remaining code in this turn was skipped",
            }
        except _CellLimitError as limit_err:
            events.warn(limit_err.code, f"batch={batch_id} · {limit_err.message}")
            outcome = {
                "status": "error",
                "code": limit_err.code,
                "message": limit_err.message,
            }
        except _HardAbortSignal as sig:
            hard_exc = sig.exc
            raise sig.exc from sig
        except (BridgeUserStop, BridgeTaskTimeout, BridgeControlFault, KeyboardInterrupt) as exc:
            hard_exc = exc
            raise
        except ToolExecutionError as tool_err:
            outcome = {
                "status": "error",
                "code": tool_err.result.get("code", "tool_error"),
                "message": str(tool_err),
                "stopped_at_step": tool_err.result.get("step", max(0, cell.step_seq - 1)),
            }
        except (ProtocolError, BridgeToolError) as proto_err:
            code_str = getattr(proto_err, "code", "invalid_arguments")
            events.warn(code_str, f"batch={batch_id} · {proto_err}")
            outcome = {
                "status": "error",
                "code": code_str,
                "message": str(proto_err),
            }
        except Exception as exc:
            tb_lines = traceback.format_exception_only(type(exc), exc)
            err_line = None
            tb = exc.__traceback__
            while tb is not None:
                if tb.tb_frame.f_code.co_filename.startswith("<cell-"):
                    err_line = tb.tb_lineno
                tb = tb.tb_next
            summary = "".join(tb_lines).strip()
            if err_line is not None:
                summary = f"Line {err_line}: {summary}"
            events.warn("code_runtime_error", f"batch={batch_id} · {summary}")
            outcome = {
                "status": "error",
                "code": "code_runtime_error",
                "message": summary,
            }
        else:
            outcome = {"status": "ok"}
        finally:
            sys.settrace(prev_trace)
            if hard_exc is None:
                try:
                    cell.close_shared_snapshot(wrap_hard_abort=False)
                except Exception:
                    pass
            else:
                cell._snapshot_open = False
            self._active_cell = None
            self._stdout_buf = None

        if cell.moved_arms:
            outcome["moved_arms"] = cell.moved_arms
        if cell.feedback:
            outcome["feedback"] = cell.feedback
        stdout_text = stdout_buf.getvalue().strip()
        if stdout_text:
            outcome["stdout"] = stdout_text
        if hasattr(events, "code_result"):
            events.code_result(batch_id, outcome, call_count=len(cell.executed_tools))
        if self.dispatcher.debug and hasattr(events, "debug_line"):
            events.debug_line(
                f"[DEBUG] 代码回执 · batch={batch_id} · status={outcome.get('status')} · "
                f"calls={len(cell.executed_tools)} · result={compact(round_positions(outcome))}"
            )

        return CellExecutionResult(
            result=outcome,
            images=tuple(cell.images),
            executed_tools=cell.executed_tools,
            call_ids=tuple(cell.call_ids),
            finish=finish_verdict,
            image_call_ids=tuple(cell.image_call_ids),
        )
