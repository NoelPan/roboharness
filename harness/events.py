"""Credential-redacted events for the transcript and plain terminal logs."""

from contextlib import contextmanager
import os
import re
import shutil
import sys
import time

from bridge.protocol import MILLIMETER_DECIMALS, POSITION_DECIMALS, compact, round_positions


CLEAR_STATUS = "\r\x1b[2K"


def format_duration(seconds) -> str:
    """Format elapsed seconds with 1s resolution, e.g. '45s', '3m14s', '1h2m5s'."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes}m{secs}s"
    if minutes:
        return f"{minutes}m{secs}s"
    return f"{secs}s"


def _non_negative_int(value):
    return value if type(value) is int and value >= 0 else None


def input_token_usage(usage):
    """Keep only provider-reported counts across OpenAI, Anthropic, and Gemini schemas."""
    if not isinstance(usage, dict):
        return {}
    counts = {}

    # Gemini usageMetadata
    if "promptTokenCount" in usage or "candidatesTokenCount" in usage or "totalTokenCount" in usage:
        prompt_tokens = _non_negative_int(usage.get("promptTokenCount"))
        cached = _non_negative_int(usage.get("cachedContentTokenCount"))
        if prompt_tokens is not None:
            counts["input_tokens"] = prompt_tokens
            if cached is not None and cached <= prompt_tokens:
                counts["cached_tokens"] = cached
        candidates = _non_negative_int(usage.get("candidatesTokenCount"))
        thoughts = _non_negative_int(usage.get("thoughtsTokenCount"))
        if candidates is not None or thoughts is not None:
            counts["output_tokens"] = (candidates or 0) + (thoughts or 0)
        total_tokens = _non_negative_int(usage.get("totalTokenCount"))
        if total_tokens is not None:
            counts["total_tokens"] = total_tokens
        return counts

    # Anthropic usage: input_tokens excludes cache_creation_input_tokens and cache_read_input_tokens
    if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:
        uncached = _non_negative_int(usage.get("input_tokens"))
        cache_create = _non_negative_int(usage.get("cache_creation_input_tokens"))
        cache_read = _non_negative_int(usage.get("cache_read_input_tokens"))
        if uncached is not None or cache_create is not None or cache_read is not None:
            total_input = (uncached or 0) + (cache_create or 0) + (cache_read or 0)
            counts["input_tokens"] = total_input
            if cache_read is not None and cache_read <= total_input:
                counts["cached_tokens"] = cache_read
        output_count = _non_negative_int(usage.get("output_tokens"))
        if output_count is not None:
            counts["output_tokens"] = output_count
        total_tokens = _non_negative_int(usage.get("total_tokens"))
        if total_tokens is not None:
            counts["total_tokens"] = total_tokens
        return counts

    # OpenAI Chat Completions & Responses usage
    key = "input_tokens" if "input_tokens" in usage else "prompt_tokens"
    total = _non_negative_int(usage.get(key))
    details = usage.get(f"{key}_details")
    cached = _non_negative_int(details.get("cached_tokens")) if isinstance(details, dict) else None
    if total is not None:
        counts["input_tokens"] = total
        if cached is not None and cached <= total:
            counts["cached_tokens"] = cached
    output_key = "output_tokens" if "output_tokens" in usage else "completion_tokens"
    output_count = _non_negative_int(usage.get(output_key))
    if output_count is not None:
        counts["output_tokens"] = output_count
    total_tokens = _non_negative_int(usage.get("total_tokens"))
    if total_tokens is not None:
        counts["total_tokens"] = total_tokens
    return counts


def consumed_tokens(usage):
    if not isinstance(usage, dict):
        return 0
    total = usage.get("total_tokens")
    if type(total) is int and total >= 0:
        return total
    input_count = usage.get("input_tokens")
    output_count = usage.get("output_tokens")
    return (
        (input_count if type(input_count) is int and input_count >= 0 else 0)
        + (output_count if type(output_count) is int and output_count >= 0 else 0)
    )


def context_token_count(usage):
    if not isinstance(usage, dict):
        return None
    input_count = usage.get("input_tokens")
    if type(input_count) is int and input_count >= 0:
        return input_count
    return None


def reasoning_token_count(usage):
    """Extract provider-reported reasoning/thought token count across OpenAI & Gemini raw usage payloads."""
    if not isinstance(usage, dict):
        return 0
    for detail_key in ("completion_tokens_details", "output_tokens_details"):
        details = usage.get(detail_key)
        if isinstance(details, dict):
            count = _non_negative_int(details.get("reasoning_tokens"))
            if count is not None:
                return count
    thoughts = _non_negative_int(usage.get("thoughtsTokenCount"))
    if thoughts is not None:
        return thoughts
    return 0


def redact(value, secrets=()):
    value = re.sub(r"data:image/[^;,\s]+;base64,[A-Za-z0-9+/=\r\n]+", "[图片内容已隐藏]", value)
    for secret in sorted((secret for secret in secrets if secret), key=len, reverse=True):
        value = value.replace(secret, "[REDACTED]")
    return re.sub(r"[\x00-\x1f\x7f]+", " ", value)


def _format_decimal(value, precision):
    try:
        return f"{value:.{precision}f}"
    except OverflowError:
        return "out-of-range"


def _format_vector(values, precision):
    return ", ".join(_format_decimal(value, precision) for value in values)


def coords(value):
    return f"({_format_vector(value, POSITION_DECIMALS)}) m"


def _tool_parameters(args, secrets):
    fields = [(key, args[key]) for key in ("arm", "camera", "query", "scope", "operation", "name") if args.get(key)]
    if isinstance(args.get("items"), list):
        items = args["items"]
        done = sum(1 for item in items if isinstance(item, dict) and item.get("status") == "completed")
        fields.append(("items", f"{done}/{len(items)}" if items else "0"))
    if args.get("grid") is True:
        fields.append(("grid", "true"))
    if isinstance(args.get("points"), list):
        fields.append(("points", str(len(args["points"]))))
    if args.get("annotate") is True:
        fields.append(("annotate", "true"))
    elif args.get("annotate") is False:
        fields.append(("annotate", "false"))
    if "seconds" in args:
        fields.append(("seconds", f"{_format_decimal(args['seconds'], 2)}s"))
    if (position := args.get("position_m")) is not None:
        fields.append(("pos_m", _format_vector(position, POSITION_DECIMALS)))
    if rel_trans := args.get("relative_translation"):
        fields.append(("delta_m", _format_vector(rel_trans["delta_m"], POSITION_DECIMALS)))
        fields.append(("frame", rel_trans["frame"]))
    if (angles := args.get("euler_deg")) is not None:
        fields.append(("rpy_deg", _format_vector(angles, 1)))
    if relative := args.get("relative_rotation"):
        fields.append(("delta_rpy_deg", _format_vector(relative["euler_deg"], 1)))
        fields.append(("frame", relative["frame"]))
    if (speed := args.get("speed_scale")) is not None and speed != 1.0:
        fields.append(("speed", _format_decimal(speed, 2)))
    if "opening_m" in args:
        fields.append(("opening_mm", _format_decimal(1000 * args["opening_m"], MILLIMETER_DECIMALS)))

    parts = []
    for key, value in fields:
        value = redact(str(value), secrets)
        if len(value) > 80:
            value = value[:79] + "…"
        parts.append(f"{key}:{value}")
    return " ".join(parts)


def _tool_meta(_call_id, batch_id, step, *, secrets=()):
    if batch_id is not None and step is not None:
        return redact(f"b{batch_id}-{step}", secrets)
    if step is not None:
        return redact(f"s{step}", secrets)
    return ""


def _format_moved_arm(arm: str, info: dict) -> str:
    counts = []
    if moves := info.get("moves"):
        counts.append(f"move×{moves}")
    if grips := info.get("grips"):
        counts.append(f"grip×{grips}")
    head = f"{arm}: {' '.join(counts)}" if counts else f"{arm}:"
    parts = [head]
    tcp = info.get("tcp")
    if isinstance(tcp, dict) and isinstance(tcp.get("position_m"), (list, tuple)) and len(tcp["position_m"]) == 3:
        parts.append(f"tcp ({_format_vector(tcp['position_m'], POSITION_DECIMALS)}) m")
    opening = info.get("opening_m")
    if isinstance(opening, (int, float)) and not isinstance(opening, bool):
        parts.append(f"open {_format_decimal(1000 * opening, MILLIMETER_DECIMALS)} mm")
    contact = info.get("contact")
    if isinstance(contact, dict) and contact.get("status"):
        parts.append(str(contact["status"]))
    elif isinstance(contact, str) and contact:
        parts.append(contact)
    return " · ".join(parts)


def _format_stdout_lines(stdout: str, secrets=(), *, max_lines: int = 8, max_line_chars: int = 200) -> list[str]:
    raw_lines = stdout.splitlines()
    if not raw_lines:
        return []
    truncated = len(raw_lines) > max_lines
    cleaned = []
    for raw in raw_lines[:max_lines]:
        line = redact(raw.expandtabs(4), secrets)
        if len(line) > max_line_chars:
            line = line[: max_line_chars - 1] + "…"
        cleaned.append(line)
    if len(cleaned) == 1 and not truncated:
        return [f"stdout: {cleaned[0]}"]
    out = ["stdout:"]
    out.extend(f"  {line}" for line in cleaned)
    if truncated:
        out.append(f"  … (共 {len(raw_lines)} 行)")
    return out


class EventLog:
    def __init__(self, secrets=(), *, display=None, debug=False):
        self.secrets = tuple(secrets)
        self.display = display
        self.debug = bool(debug)
        self.requests = []
        self.warnings = {}
        self.context_tokens = 0
        self.total_tokens = 0
        self._status = ""
        self._task = ""
        self._plan_items = ()
        self._task_started_at = None
        self._in_code_cell_depth = 0

    @contextmanager
    def in_code_cell(self):
        self._in_code_cell_depth += 1
        try:
            yield
        finally:
            self._in_code_cell_depth -= 1

    def code_cell(self, batch_id, code: str):
        lines = code.rstrip().splitlines()
        if not lines:
            return
        redacted = [redact(line.expandtabs(4), self.secrets) for line in lines]
        if self.display is not None:
            unit = "line" if len(redacted) == 1 else "lines"
            self.display.append(
                "code",
                "\n".join(redacted),
                parameters=f"{len(redacted)} {unit}",
                meta=f"b{batch_id}",
            )
            return
        self.clear_status()
        is_tty = sys.stdout.isatty()
        header = f"run_python · batch={batch_id} · {len(redacted)} 行"
        out_lines = [f"\x1b[36m{header}\x1b[0m" if is_tty else header]
        for line in redacted:
            if is_tty:
                if line.lstrip().startswith("#"):
                    out_lines.append(f"  \x1b[90m│ {line}\x1b[0m")
                else:
                    out_lines.append(f"  \x1b[90m│\x1b[0m {line}")
            else:
                out_lines.append(f"  │ {line}")
        print("\n".join(out_lines), flush=True)

    def code_result(self, batch_id, outcome: dict, *, call_count: int = 0):
        del batch_id, call_count
        if not isinstance(outcome, dict):
            return
        status = outcome.get("status", "ok")
        summary_lines: list[str] = []

        header_parts: list[str] = []
        if status != "ok":
            if status == "warning":
                warnings = outcome.get("warnings") or ()
                codes = [str(w.get("code")) for w in warnings if isinstance(w, dict) and w.get("code")]
                tag = ", ".join(codes) if codes else str(outcome.get("code") or "")
                header_parts.append(f"warning ({tag})" if tag else "warning")
            else:
                code_str = outcome.get("code")
                header_parts.append(f"{status} ({code_str})" if code_str else str(status))

        obs_counts: dict[str, int] = {}
        for item in outcome.get("feedback") or ():
            if isinstance(item, dict):
                name = item.get("name")
                if name in ("show", "locate", "measure", "wait", "get_info"):
                    obs_counts[name] = obs_counts.get(name, 0) + 1
        if obs_counts:
            header_parts.append(" · ".join(f"{name}×{count}" for name, count in obs_counts.items()))

        if header_parts:
            summary_lines.append(" · ".join(header_parts))

        for arm, info in (outcome.get("moved_arms") or {}).items():
            if isinstance(info, dict):
                summary_lines.append(_format_moved_arm(str(arm), info))

        if stdout := outcome.get("stdout"):
            if isinstance(stdout, str) and stdout.strip():
                summary_lines.extend(_format_stdout_lines(stdout, self.secrets))

        if not summary_lines:
            return

        if self.display is not None:
            message = "\n".join(redact(line, self.secrets) for line in summary_lines)
            self.display.append("code_result", message)
            return

        self.clear_status()
        is_tty = sys.stdout.isatty()
        out_lines = []
        for idx, line in enumerate(summary_lines):
            safe = redact(line, self.secrets)
            prefix = "  ↳ " if idx == 0 else "    "
            text = f"{prefix}{safe}"
            out_lines.append(f"\x1b[90m{text}\x1b[0m" if is_tty else text)
        print("\n".join(out_lines), flush=True)

    def debug_line(self, message):
        if not self.debug:
            return
        self._write("debug", tuple(str(message).splitlines()), color=36)

    def record_usage(self, usage):
        delta = consumed_tokens(usage)
        ctx = context_token_count(usage)
        if delta:
            self.total_tokens += delta
        if ctx is not None:
            self.context_tokens = ctx
        if self.display is not None and (delta or ctx is not None):
            self.display.set_tokens(self.total_tokens, context_tokens=self.context_tokens)

    def line(self, message, *, color=None, kind="local"):
        self._write(kind, (message,), color=color)

    def thinking(self, text):
        cleaned = text.strip()
        if not cleaned:
            return
        self._write("thinking", tuple(cleaned.splitlines()), color=90)

    def _write(self, kind, lines, *, color=None):
        if self.display is not None and kind == "progress":
            return
        message = "\n".join(redact(line, self.secrets) for line in lines)
        if self.display is not None:
            self.display.append(kind, message)
            return
        self.clear_status()
        if color is not None and sys.stdout.isatty():
            message = f"\x1b[{color}m{message}\x1b[0m"
        print(message, flush=True)

    def model_wait(self, role):
        if role != "main" or self._status:
            return
        label = "thinking"
        if self.display is not None:
            self._status = label
            self.display.set_status(label)
        elif (
            sys.stdout.isatty()
            and os.getenv("TERM") != "dumb"
            and shutil.get_terminal_size().columns > len(label)
        ):
            self._status = label
            print(CLEAR_STATUS + label, end="", flush=True)

    def clear_status(self):
        if not self._status:
            return
        self._status = ""
        if self.display is not None:
            self.display.set_status("")
        else:
            print(CLEAR_STATUS, end="", flush=True)

    def warn(self, code, message):
        self.warnings[code] = self.warnings.get(code, 0) + 1
        self.line(f"WARN · {message}", color=33, kind="warning")

    def begin(self, task_id, task):
        self.requests.clear()
        self.warnings.clear()
        self.context_tokens = 0
        self._task_started_at = time.monotonic()
        self._task = redact(task, self.secrets)
        self._plan_items = ()
        if self.display is not None:
            self.display.set_task(self._task, (), completed=False)
            self.display.set_context_tokens(0)
        self.line(task if self.display is not None else f"{task_id} · {task}", kind="user")

    def plan_updated(self, context, previous=()):
        plan = context.get("plan") or ()
        self.task_progress(context)
        if self.display is not None:
            if plan != previous:
                self.line("Updated plan" if plan else "Cleared plan", kind="update")
            return
        if not plan:
            self._write("model", [f"{context['task_id']} · 清空任务清单"])
            return
        marks = {"completed": "✓", "in_progress": "•", "pending": "·"}
        lines = [f"{context['task_id']} · 任务清单 · {len(plan)} 项"]
        lines.extend(f"  {marks.get(item['status'], '·')} {item['goal']}" for item in plan)
        self._write("model", lines)

    def task_progress(self, context):
        if self.display is None:
            return
        plan = context.get("plan") or ()
        self._task = redact(context["task"], self.secrets)
        self._plan_items = tuple((redact(item["goal"], self.secrets), item["status"]) for item in plan)
        self.display.set_task(self._task, self._plan_items, completed=False)

    def emit(self, event, **fields):
        if event == "model_request":
            self.requests.append(fields)
        elif event in ("collision", "viewer_shutdown_timeout"):
            self.warnings[event] = self.warnings.get(event, 0) + 1

    def tool_call(self, call_id, step, tool, args, *, batch_id=None):
        if self._in_code_cell_depth > 0:
            if self.debug:
                self._emit_debug_call(call_id, step, tool, args, batch_id=batch_id)
            return
        meta = _tool_meta(call_id, batch_id, step, secrets=self.secrets)
        if self.display is not None:
            self.display.append(
                "tool",
                redact(tool, self.secrets),
                parameters=_tool_parameters(args, self.secrets),
                meta=meta,
            )
            if self.debug:
                self._emit_debug_call(call_id, step, tool, args, batch_id=batch_id)
            return
        fields = [tool, f"id={call_id}"]
        if batch_id is not None:
            fields.append(f"batch={batch_id}")
        if step is not None:
            fields.append(f"step={step}")
        for key in ("arm", "camera", "query", "scope", "operation", "name"):
            if value := args.get(key):
                fields.append(f"{key}={str(value)[:120]}")
        if isinstance(args.get("items"), list):
            items = args["items"]
            done = sum(1 for item in items if isinstance(item, dict) and item.get("status") == "completed")
            fields.append(f"items={done}/{len(items)}" if items else "items=0")
        if args.get("grid") is True:
            fields.append("grid=true")
        if isinstance(args.get("points"), list):
            fields.append(f"points={len(args['points'])}")
        if args.get("annotate") is True:
            fields.append("annotate=true")
        elif args.get("annotate") is False:
            fields.append("annotate=false")
        if "seconds" in args:
            fields.append(f"等待 {_format_decimal(args['seconds'], 2)} s")
        if args.get("position_m") is not None:
            fields.append("目标 " + coords(args["position_m"]))
        if args.get("relative_translation") is not None:
            rel_trans = args["relative_translation"]
            fields.append(f"相对平移 {coords(rel_trans['delta_m'])} · frame={rel_trans['frame']}")
        if args.get("euler_deg") is not None:
            angles = _format_vector(args["euler_deg"], 1)
            fields.append(f"目标欧拉角 ({angles})°")
        if args.get("relative_rotation") is not None:
            relative = args["relative_rotation"]
            angles = _format_vector(relative["euler_deg"], 1)
            fields.append(f"相对欧拉角 ({angles})° · frame={relative['frame']}")
        if (speed := args.get("speed_scale")) is not None and speed != 1.0:
            fields.append(f"speed={_format_decimal(speed, 2)}")
        if "opening_m" in args:
            opening = _format_decimal(1000 * args["opening_m"], MILLIMETER_DECIMALS)
            fields.append(f"目标开度 {opening} mm")
        self.line(" · ".join(fields), color=32)
        if self.debug:
            self._emit_debug_call(call_id, step, tool, args, batch_id=batch_id)

    def _emit_debug_call(self, call_id, step, tool, args, *, batch_id=None):
        meta_parts = [f"id={call_id}"]
        if batch_id is not None:
            meta_parts.append(f"batch={batch_id}")
        if step is not None:
            meta_parts.append(f"step={step}")
        payload = compact(round_positions(args))
        self.debug_line(f"[DEBUG] 调用 · {tool} · {' · '.join(meta_parts)} · args={payload}")

    def warn_tool_error(self, call_id, tool, result):
        if result.get("status") == "error":
            code = result.get("code", "error")
            self.warn(code, f"{tool} · id={call_id} · {result.get('message', code)}")

    def tool_result(self, call_id, tool, result, *, image_count=0, warnings=()):
        self.warn_tool_error(call_id, tool, result)
        if self.debug:
            receipt = dict(result) if isinstance(result, dict) else {"value": result}
            if warnings and "warnings" not in receipt:
                receipt["warnings"] = list(warnings)
            img_suffix = f" · images={image_count}" if image_count else ""
            payload = compact(round_positions(receipt))
            self.debug_line(f"[DEBUG] 回执 · {tool} · id={call_id}{img_suffix} · result={payload}")
        if tool == "edit_skill" and result.get("status") == "ok":
            label = "deleted skill" if result["operation"] == "delete" else "edited skill"
            message = f"{label} · {result['name']}"
            self.line(message if self.display is not None else f"• {message}", kind="update")
            return
        if self.display is not None or tool != "move" or result.get("status") != "ok" or not result.get("approximate"):
            return
        fields = [tool, f"id={call_id}"]
        args = result.get("arguments")
        if isinstance(args, dict) and (arm := args.get("arm")):
            fields.append(f"arm={arm}")
        if note := result.get("note"):
            fields.append(str(note))
        if (path := result.get("path")) is not None:
            fields.append(f"path={path}")
        for key, label in (("target", "目标"), ("planned", "规划"), ("actual", "实测")):
            pose = result.get(key)
            pos = pose.get("position_m") if isinstance(pose, dict) else None
            if isinstance(pos, (list, tuple)) and pos and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in pos
            ):
                fields.append(f"{label} {coords(pos)}")
        pos_err = result.get("position_error_m")
        rot_err = result.get("rotation_error_deg")
        err_parts = []
        if isinstance(pos_err, (int, float)) and not isinstance(pos_err, bool):
            err_parts.append(f"{1000 * pos_err:.{MILLIMETER_DECIMALS}f} mm")
        if isinstance(rot_err, (int, float)) and not isinstance(rot_err, bool):
            err_parts.append(f"{rot_err:.1f}°")
        if err_parts:
            fields.append("实测相对原目标偏差 " + " / ".join(err_parts))
        self.line(" · ".join(f for f in fields if f), color=37)

    def locate_receipt(self, call_id, report):
        if self.display is not None or self.debug or self._in_code_cell_depth > 0:
            return
        payload = compact(round_positions(report))
        self.line(f"locate 回执 · id={call_id} · {payload}", color=37)

    def _task_duration_text(self, result) -> str | None:
        raw = result.get("duration_s")
        if raw is None:
            raw = result.get("elapsed_s")
        if raw is None and self._task_started_at is not None:
            raw = time.monotonic() - self._task_started_at
        if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        return format_duration(raw)

    def finish(self, result):
        evaluation = result.get("evaluation") or {}
        verdict = evaluation.get("truth_success")
        physical = "通过" if verdict else "未通过" if verdict is False else None
        status = result["status"]
        reason = result.get("reason") or ""
        duration = self._task_duration_text(result)
        self._task_started_at = None
        status_head = f"{status} · {duration}" if status in ("completed", "failed") and duration is not None else status
        conclusion = f"{status_head} · {reason}" if reason else status_head
        if self.display is not None:
            if status == "completed" and not self._plan_items and self._task:
                self.display.set_task(self._task, (), completed=True)
            model = result.get("model")
            if model and model.get("message"):
                self.line(model["message"], kind="model")
                if model["message"] == reason:
                    conclusion = status_head
            summary = f"{result['task_id']} · {conclusion}"
            if physical is not None:
                summary += f" · 物理评估 {physical}"
            self.line(summary)
            return
        warnings = " · ".join(f"{key}×{value}" for key, value in self.warnings.items())
        parts = [result["task_id"], conclusion]
        if physical is not None:
            parts.append(f"物理评估 {physical}")
        parts.append(f"工具 {result['tool_calls']} 次")
        if status not in ("completed", "failed") and duration is not None:
            parts.append(duration)
        if warnings:
            parts.append(warnings)
        self.line(" · ".join(parts))
