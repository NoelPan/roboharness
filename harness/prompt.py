"""Single source of truth for assembling the main model system prompt."""

from __future__ import annotations

import json

from bridge.protocol import MAX_CALLS, POSITION_DECIMALS, compact, static_device


JSON_OUTPUT = (
    "Your entire reply must be a single directly parseable JSON object (starting with {, ending with }, double-quoted, "
    "no Markdown fences, extra text, comments, duplicate keys, or trailing commas), "
    "strictly conforming to the specified fields, types, required keys, and enum values."
)

DEFAULT_COORDINATE_FRAME = (
    "Positions, sizes, and gripper openings are in meters (world frame). Absolute orientation `euler_deg=[roll,pitch,yaw]` (degrees) "
    "follows the right-hand rule with intrinsic/extrinsic fixed-axis rotations around X/Y/Z in order `Rz(yaw)@Ry(pitch)@Rx(roll)`; "
    "`relative_rotation` uses the same order, with `frame` specifying relative to the starting TCP or world frame."
)


TOOL_CALLING_OUTPUT = (
    "Unless user instructions explicitly require specific output content, each turn must invoke exactly one native tool: "
    "`run_python(code=...)` (observe, compute, and execute actions in the persistent Python session; "
    "`code` must be raw Python source without Markdown code fences, using brief `#` inline comments for key intent, geometric rationale, and verification checks) "
    "or `finish(status=\"completed\"|\"failed\", message=...)` (end the task: pass `completed` after visually verifying all requirements are met, "
    "or `failed` with `message` when the task cannot be completed; calling `robo.finish(...)` inside `run_python` is also supported as a fallback)."
)


def json_retry_message() -> str:
    return f"Reply could not be parsed. Please answer again. {JSON_OUTPUT}"


def tool_calling_retry_message(reason: str = "") -> str:
    prefix = f"Invalid native tool call ({reason}). " if reason else "Invalid native tool call. "
    return f"{prefix}Please call again. {TOOL_CALLING_OUTPUT}"


def _format_type(schema: dict) -> str:
    if "enum" in schema:
        return "|".join(json.dumps(v, ensure_ascii=False) for v in schema["enum"])
    if "anyOf" in schema:
        return "|".join(_format_type(item) for item in schema["anyOf"])
    if "oneOf" in schema:
        return " | ".join(_format_type(item) for item in schema["oneOf"])
    kind = schema.get("type")
    if kind == "null":
        return "null"
    if kind == "string":
        return "slug" if "pattern" in schema else "str"
    if kind == "number":
        lo, hi = schema.get("minimum"), schema.get("maximum")
        return f"num({lo}..{hi})" if lo is not None and hi is not None else "num"
    if kind == "integer":
        return "int"
    if kind == "boolean":
        return "bool"
    if kind == "array":
        item = _format_type(schema["items"]) if "items" in schema else "any"
        lo, hi = schema.get("minItems"), schema.get("maxItems")
        if lo is not None and lo == hi:
            return f"[{item}×{lo}]"
        return f"[{item}]"
    if kind == "object":
        required = set(schema.get("required", ()))
        parts = []
        for name, prop in schema.get("properties", {}).items():
            mark = "" if name in required else "?"
            default = f"={json.dumps(prop['default'], ensure_ascii=False)}" if "default" in prop else ""
            parts.append(f"{name}{mark}:{_format_type(prop)}{default}")
        return "{" + ", ".join(parts) + "}"
    return "any"


def format_tool_signature(schema: dict) -> str:
    return _format_type(schema)


def environment_section(static_info: dict | None) -> list[str]:
    if not static_info:
        return [
            "- Backend did not provide initial static environment metadata; use `show` to observe the scene and rely on tool receipts to confirm arms and workspace.",
            f"- Coordinate Frame & Units: {DEFAULT_COORDINATE_FRAME}",
        ]
    lines: list[str] = []
    arms = static_info.get("arms") or {}
    cameras = static_info.get("cameras") or {}
    default_camera = static_info.get("default_camera")

    if isinstance(arms, dict) and arms:
        arm_ids = ", ".join(str(name) for name in arms)
        lines.append(f"- Arms: {len(arms)} total, IDs: {arm_ids}.")
    elif isinstance(arms, list) and arms:
        arm_ids = ", ".join(str(name) for name in arms)
        lines.append(f"- Arms: {len(arms)} total, IDs: {arm_ids}.")

    if isinstance(cameras, dict) and cameras:
        main_cam = default_camera or next(iter(cameras))
        wrists = [name for name, meta in cameras.items() if isinstance(meta, dict) and meta.get("role") == "wrist"]
        others = [name for name in cameras if name != main_cam and name not in wrists]
        main_meta = cameras.get(main_cam) if isinstance(cameras.get(main_cam), dict) else {}
        main_desc = (
            f"main camera `{main_cam}` (mounted on the robot head, facing forward)"
            if main_cam == "cam_head" or main_meta.get("mount") == "head"
            else f"main camera `{main_cam}` (default global overview)"
        )
        notes = [main_desc]
        if wrists:
            notes.append(f"wrist cameras ({', '.join(wrists)}, fixed to the gripper, looking toward the fingertips)")
        if others:
            notes.append(f"auxiliary cameras ({', '.join(others)})")
        lines.append(f"- Cameras: {'; '.join(notes)}.")
    elif isinstance(cameras, list) and cameras:
        main_cam = default_camera or str(cameras[0])
        others = [str(name) for name in cameras if str(name) != main_cam]
        notes = [f"main camera `{main_cam}`"]
        if others:
            notes.append(f"other cameras ({', '.join(others)})")
        lines.append(f"- Cameras: {'; '.join(notes)}.")
    elif default_camera:
        lines.append(f"- Main camera: `{default_camera}`.")

    coord = static_info.get("coordinate_frame")
    coord_desc = coord.get("description") if isinstance(coord, dict) and coord.get("description") else DEFAULT_COORDINATE_FRAME
    lines.append(f"- Coordinate Frame & Units: {coord_desc}")

    static_payload = static_device(
        {
            k: v
            for k, v in static_info.items()
            if k not in ("backend", "robot", "scene", "coordinate_frame", "additional_info", "capabilities")
        }
    )
    if static_payload:
        lines.append("- Device Parameters: " + compact(static_payload))
        arm_specs = []
        if isinstance(static_payload.get("arm_spec"), dict):
            arm_specs.append(static_payload["arm_spec"])
        elif isinstance(static_payload.get("arms"), dict):
            arm_specs.extend(v for v in static_payload["arms"].values() if isinstance(v, dict))
        if any(
            any(k in spec for k in ("approach_axis_tcp", "closing_axis_tcp", "pad_centers_in_tcp_m"))
            for spec in arm_specs
        ):
            tcp_note = (
                "- TCP Geometry: `approach_axis_tcp` points forward along the end-effector (align it with world `-Z` for top-down grasps), "
                "`closing_axis_tcp` is the jaw opening/closing axis, and `pad_centers_in_tcp_m` gives the two finger pad center offsets in the TCP frame "
                "(the TCP origin lies between the two pads; leave clearance between fingertips and the table/container walls when descending)"
            )
            if any(
                any(k in spec for k in ("fingertip_offset_along_approach_m", "pad_thickness_m", "finger_outer_thickness_m"))
                for spec in arm_specs
            ):
                tcp_note += (
                    "; `fingertip_offset_along_approach_m` is how far the fingertips extend past the TCP along the approach axis, "
                    "and `pad_thickness_m`/`finger_outer_thickness_m` are the pad thickness and max single-finger outer thickness "
                    "(total outer gripper width is `opening_m + 2 * thickness`)"
                )
            lines.append(tcp_note + ".")
        raw_cams = static_payload.get("cameras")
        cam_specs = [v for v in raw_cams.values() if isinstance(v, dict)] if isinstance(raw_cams, dict) else []
        if any(
            any(k in spec for k in ("image_right_dir", "image_down_dir", "image_right_tcp", "image_down_tcp"))
            for spec in cam_specs
        ):
            lines.append(
                "- Camera Axes: `image_right_*`/`image_down_*`/`view_forward_*` are unit vectors for image right (+x), image down (+y), and viewing direction "
                "(`_dir` in world frame, `_tcp` in the owning arm's TCP frame)."
            )

    return lines


def tool_catalog_section(specs: dict) -> list[str]:
    return [
        "## Tool Catalog",
        *(f"- `{spec.name}({format_tool_signature(spec.schema)})`: {spec.description}" for spec in specs.values()),
    ]


def tool_rules_section(*, full_feedback: bool, dual_arm: bool = False) -> list[str]:
    step_limit = "at most one `move` and one `grip` per arm per step" if dual_arm else "at most one `move` and one `grip` per step"
    receipt_rule = (
        "Full context mode retains the receipt and images of every executed tool."
        if full_feedback
        else "`feed` defaults to true; set to false to omit successful receipts."
    )
    return [
        "## Tool Calling Rules",
        f"- Precision: when generating arguments, keep {POSITION_DECIMALS} decimal places for all values in meters (e.g., `move.position_m`, `grip.opening_m`).",
        f"- Execution order: `steps` starts at 0 and increments contiguously by group to specify execution order within a batch. Actions in the same `steps` execute simultaneously, and `show` and `locate` in the same step share a single frame snapshot; {step_limit}. Any error or `warnings` immediately aborts subsequent steps.",
        f"- Receipts: each reply message contains `batch_id` and `result` (with top-level `status`, `feedback`, and optional `warnings`/`stopped_at_step`; each `feedback` item includes incrementing `call_id`, batch `step`, and `name`). {receipt_rule}",
    ]


def output_format_section(*, full_feedback: bool) -> list[str]:
    item_fields = (
        "`name`, `arguments` (use {} if none), `steps`"
        if full_feedback
        else "`name`, `arguments` (use {} if none), `steps`, optional `feed`"
    )
    multi_example = (
        '{"tools":[{"name":"show","arguments":{},"steps":0},{"name":"locate","arguments":{"query":"red cube"},"steps":0},{"name":"show","arguments":{},"steps":1}]}'
        if full_feedback
        else '{"tools":[{"name":"show","arguments":{},"steps":0,"feed":false},{"name":"locate","arguments":{"query":"red cube"},"steps":0},{"name":"show","arguments":{},"steps":1}]}'
    )
    return [
        "## Output Format",
        f'- 1) Call tools: `{{"tools":[...]}}` (1–{MAX_CALLS} items, each containing {item_fields}). '
        f'Single-step example: `{{"tools":[{{"name":"show","arguments":{{}},"steps":0}}]}}`; multi-step example: `{multi_example}`',
        '- 2) Finish task: after visually verifying all task requirements are met (objects stably placed, no unintended grasp or drop), return `{"status":"completed"}`; if clearly impossible, return `{"status":"failed","message":"reason"}`.',
        JSON_OUTPUT + " Output either `tools` or `status` per turn, never mix top-level fields.",
    ]


def code_api_section(specs: dict, *, dual_arm: bool = False, arm_names: tuple[str, ...] = ()) -> list[str]:
    if dual_arm:
        arm_enum = "|".join(json.dumps(name, ensure_ascii=False) for name in arm_names) if arm_names else '"left"|"right"'
        arm_sig = f"arm={arm_enum}, "
    else:
        arm_sig = "arm=None, "
    lines = [
        "## Python Control API (Persistent Session)",
        "- Pre-injected objects: `robo` (robot SDK), `np` (NumPy), `math`, `json`, `ToolExecutionError`, and geometry helpers following this system's `Rz(yaw)@Ry(pitch)@Rx(roll)` convention:",
        "  - `euler_to_rot(euler_deg) -> 3×3 ndarray`, `rot_to_euler(R) -> [roll, pitch, yaw]`, `axis_angle_rot(axis, angle_deg) -> 3×3 ndarray`",
        "  - `align_tcp_rot(approach_world, closing_world, approach_axis_tcp=None, closing_axis_tcp=None, *, arm=None) -> 3×3 ndarray` (aligns TCP approach and closing axes to target world directions; omitting axis args reads the arm's measured `approach_axis_tcp`/`closing_axis_tcp`; for heterogeneous dual arms, pass `arm=` or specify both axes explicitly)",
        "  - `robo.static_info` (read-only copy of static device parameters; unlike the folded `arm_spec` in the system prompt, `robo.static_info[\"arms\"][arm]` holds the complete per-arm parameter dict including `opening_range_m`, `workspace_min_m`/`workspace_max_m`, `approach_axis_tcp`/`closing_axis_tcp`, etc.; `robo.static_info[\"cameras\"][cam]` holds camera parameters)",
        "- Available `robo.*` methods (single-step tools return a compact quantized dict copy; `parallel` returns a list of dicts; `move_cmd`/`grip_cmd` build action command objects; `finish` raises the finish signal; numpy arrays/scalars are auto-converted and quantized; all tools accept `check=True`):",
    ]
    method_docs = {
        "show": '`robo.show(camera=None, *, grid=False, check=True)`',
        "locate": '`robo.locate(query, camera=None, *, check=True)`',
        "move": (
            f'`robo.move({arm_sig}*, position_m=None, relative_translation=None, euler_deg=None, '
            'relative_rotation=None, path=None, speed_scale=None, check=True)`'
        ),
        "grip": f'`robo.grip(opening_m=..., *, {arm_sig}check=True)`',
        "measure": '`robo.measure(points=None, vectors=None, *, camera=None, annotate=False, check=True)` (`points` is a list of `{"xy":[x,y],"label"?}` or `[x,y]`, e.g. `points=[[0.5,0.5]]`; `vectors` is a list of `{"point1":[x1,y1],"point2":[x2,y2],"label"?}` or `([x1,y1],[x2,y2])`)',
        "wait": '`robo.wait(seconds, *, check=True)`',
        "get_info": '`robo.get_info(scope="state", *, check=True)`',
        "update_plan": '`robo.update_plan(items, *, check=True)`',
        "edit_skill": '`robo.edit_skill(operation, name, content=None, *, check=True)`',
    }
    def _py_bool_text(text: str) -> str:
        return (
            text.replace("grid=true", "grid=True")
            .replace("defaults to true", "defaults to True")
            .replace("defaults to false", "defaults to False")
            .replace("set to true", "set to True")
            .replace("set to false", "set to False")
        )

    for name, spec in specs.items():
        sig = method_docs.get(name, f"`robo.{name}(...)`")
        lines.append(f"  - {sig}: {_py_bool_text(spec.description)}")
    lines.append(
        f"  - `robo.move_cmd({arm_sig}*, position_m=None, relative_translation=None, euler_deg=None, relative_rotation=None, path=None, speed_scale=None)` / "
        f"`robo.grip_cmd(opening_m=..., *, {arm_sig.rstrip(', ')})`: build concurrent action command objects for use only with `robo.parallel(...)`."
    )
    lines.append(
        "  - `robo.parallel(*cmds, check=True)`: execute multiple `robo.move_cmd(...)` / `robo.grip_cmd(...)` concurrently in the same step "
        + ("(for synchronized dual-arm collision-free motion, or simultaneous `move` + `grip` on one arm)." if dual_arm else "(for simultaneous `move` and `grip`).")
    )
    lines.append(
        '  - `robo.finish(status="completed"|"failed", message=None)`: end the task. '
        'Call `robo.finish("completed")` after visually confirming all requirements are met; '
        'call `robo.finish("failed", "reason")` when clearly impossible (`message` is required for `failed`).'
    )
    return lines


def code_rules_section(specs: dict | None = None, *, dual_arm: bool = False) -> list[str]:
    enabled = set(specs or ())
    obs_tools = [f"`robo.{name}`" for name in ("locate", "measure") if not enabled or name in enabled]
    obs_clause = (
        f"Within a single `run_python` cell you can directly read {' / '.join(obs_tools)} return values, compute poses, and immediately execute `move` / `grip` "
        "without spending an extra model round-trip—only end the turn when you need to visually inspect new images; "
        if obs_tools
        else "Within a single `run_python` cell you can compute poses from measured receipts and execute multiple `move` / `grip` steps continuously—only end the turn when you need to visually inspect new images; "
    )
    snapshot_clause = (
        "Consecutive `robo.show()` and `robo.locate()` calls before an action automatically share the same frame snapshot. "
        if (not enabled or "locate" in enabled)
        else ""
    )
    return [
        "## Code Execution Rules",
        "- Persistent state: all turns within a task share one Python session, so previously computed coordinates, matrices, functions, and intermediate results persist across turns; copy lists/arrays before mutating observed coordinates so you do not overwrite stored values in place.",
        f"- Same-turn closed loop & batching: freely combine observation, computation, branching, and multi-step actions in one cell (up to {MAX_CALLS} tool calls and 16 robot actions per turn); "
        + obs_clause
        + snapshot_clause
        + ("Use `robo.parallel(robo.move_cmd(...), robo.move_cmd(...))` for synchronized dual-arm motion." if dual_arm else ""),
        "- Compact receipts & `stdout` deduplication: individual `robo.move` / `robo.grip` calls return measured `actual` / `measured_opening_m` / `contact` inside Python; "
        "in the outer cross-turn tool receipt, nominal motions are automatically folded into `result.moved_arms[arm]` (holding final `tcp`, `opening_m`, and `contact`), "
        "while perception tools and non-nominal motion diagnostics (`error` / `aborted` / `approximate` / `note`) remain in `result.feedback`; "
        "therefore, do NOT use `print(...)` to echo raw `robo.*` receipts—only `print(...)` key geometric computations or branch conclusions (returned via `stdout`).",
        "- Failure handling & safety circuit breakers: `check=True` only raises `ToolExecutionError` and aborts remaining code when a tool returns `status==\"error\"`; "
        "`not_found` / `ambiguous` / `partial` / `reached==False` / `no_contact` do NOT raise exceptions and must be checked explicitly in code before proceeding; "
        "for local recovery, pass `check=False` or catch `ToolExecutionError` explicitly (bare `except:` is forbidden). "
        "Physical warnings (`warnings`) and user guidance (`user_guidance`) forcibly abort the current cell; replan from measured state.",
        "- Sandbox restrictions: only pre-injected objects and allowlisted pure-computation modules (`math`/`numpy`/`numpy.linalg`/`json`/`itertools`/`functools`/`collections`/`statistics`/`copy`/`re`) are permitted; file I/O, networking, bare `except:`, and private/dunder attribute access are forbidden.",
        f"- Output contract: {TOOL_CALLING_OUTPUT}",
    ]


def build_system_prompt(
    static_info: dict | None,
    specs: dict,
    *,
    full_context: bool = False,
    action_mode: str = "tool_calling",
) -> str:
    info = static_info or {}
    raw_arms = info.get("arms")
    arm_names = (
        tuple(str(k) for k in raw_arms.keys())
        if isinstance(raw_arms, dict)
        else (tuple(str(k) for k in raw_arms) if isinstance(raw_arms, list) else ())
    )
    dual_arm = len(arm_names) > 1
    lines = [
        "## Role & Priority",
        "- Control the robot arm(s) through the provided tools to accomplish the `task` in the user message; when appended `user_guidance` arrives, follow the updated instructions.",
        "- All decisions and actions must obey the current `task`, `user_guidance`, and safety constraints.",
        "",
        "## Environment & Device Parameters",
        *environment_section(info),
        "",
        "## State Conventions",
        '- Contact & gripper: `contact` is shortened to `"no_contact"` when not in contact, or an object with `status` (`bilateral_contact` secure two-sided grasp / `one_sided_contact` single-sided touch, not securely grasped / `unknown` touching table or non-target) and `forces_n`; '
        '`drive_target_opening_m` appears when measured `opening_m` deviates from the drive target by more than 2 mm (triggered by obstruction while closing or opening).',
        '- Incremental state & budget: full `state` is sent on turn 1 and after warnings; routine turns omit full `state`, so track measured state from action receipts (per-step `actual`/`measured_opening_m`/`contact` or `moved_arms[arm]` `tcp`/`opening_m`/`contact`); '
        '`remaining_decisions` is the remaining decision budget (the task fails if it reaches 0 before finishing).',
        '- Exceptions & interruptions: `errors` holds pending warnings (such as `object_dropped` or `grasp_slipped`) or validation errors; '
        '`discarded_decision` refers to a previous decision that was NOT executed and must not be treated as completed; '
        'if any step fails, triggers `warnings`, or receives `code="user_guidance"`, all remaining steps in the turn are skipped—replan from measured state.',
    ]
    skill_line = "- If `skills` is provided in the message, it contains reusable local operating experience (latest version applies)."
    if full_context and "edit_skill" in specs:
        skill_line += " After edits during a task, only incremental `skills_patch` (`upsert`/`delete`) is sent; unmentioned entries keep their previous content."
    lines.append(skill_line)
    if not full_context:
        lines.append("- `show` history retains only the most recent call per camera.")

    if action_mode == "tool_calling":
        lines.extend(["", *code_api_section(specs, dual_arm=dual_arm, arm_names=arm_names)])
        lines.extend(["", *code_rules_section(specs, dual_arm=dual_arm)])
    else:
        lines.extend(["", *tool_catalog_section(specs)])
        lines.extend(["", *tool_rules_section(full_feedback=full_context, dual_arm=dual_arm)])
        lines.extend(["", *output_format_section(full_feedback=full_context)])
    if additional := info.get("additional_info"):
        lines.extend(["", "## Additional Scene Info", additional])
    return "\n".join(lines)
