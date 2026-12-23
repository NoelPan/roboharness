"""Harness-local tool definitions, local plan/skill handlers, timeline orchestration, and bridge dispatch."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import io
from itertools import groupby
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from PIL import Image, ImageDraw, ImageFont

from bridge.base import RobotBridge
from bridge.protocol import (
    ActionCommand,
    BridgeControlFault,
    BridgeTaskTimeout,
    BridgeToolError,
    BridgeUnknownExecution,
    BridgeUserStop,
    ProtocolError,
    TEXT,
    TOOL_BATCH_SCHEMA,
    ToolCall,
    compact,
    compact_tool_feedback,
    error_payload,
    nullable_schema,
    object_schema,
    round_positions,
    validate,
    vector_schema,
)

from .config import ROOT, TOOLS_DEFAULTS


LOCAL_TOOLS = frozenset({"update_plan", "edit_skill"})
LOCATE_QUERY_HINT = (
    "Use a short noun phrase with simple modifiers + object name for `query`, e.g. 'red cup' or 'white box'. "
    "Pass one object category per call; avoid local position, size, or orientation descriptions."
)
SKILLS_DIR = Path(__file__).resolve().with_name("skills")
DEBUG_MEASURE_DIR = ROOT / "artifacts" / "debug_measure"
SKILL_NAME = re.compile(r"^[a-z0-9]+(?:[-_][a-z0-9]+)*$")
MAX_SKILL_NAME_LENGTH = 120
_DEBUG_POINT_COLORS = (
    "#ff3b30",
    "#00e5ff",
    "#ffd60a",
    "#34c759",
    "#ff2d55",
    "#af52de",
    "#5ac8fa",
    "#a8ff00",
)
_CJK_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_DEBUG_FONT_CACHE: dict[int, object] = {}


def _debug_font(size: int = 13):
    cached = _DEBUG_FONT_CACHE.get(size)
    if cached is not None:
        return cached
    for candidate in _CJK_FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                font = ImageFont.truetype(candidate, size=size)
                _DEBUG_FONT_CACHE[size] = font
                return font
            except OSError:
                continue
    font = ImageFont.load_default()
    _DEBUG_FONT_CACHE[size] = font
    return font


def _render_grid_overlay(rgb_jpeg: bytes) -> bytes:
    """Overlay a 0..1 normalized coordinate grid (0.1 major lines, 0.05 edge ticks) onto an RGB JPEG."""
    with Image.open(io.BytesIO(rgb_jpeg)) as opened:
        base = opened.convert("RGBA")
    width, height = base.size
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _debug_font(11)

    # Minor border ticks at 0.05, 0.15, ..., 0.95
    tick_len = 5
    for step_idx in range(1, 20, 2):
        frac = step_idx / 20.0
        px = min(max(int(round(frac * (width - 1))), 0), width - 1)
        py = min(max(int(round(frac * (height - 1))), 0), height - 1)
        draw.line((px, 0, px, tick_len), fill=(255, 255, 255, 160), width=1)
        draw.line((px, height - 1 - tick_len, px, height - 1), fill=(255, 255, 255, 160), width=1)
        draw.line((0, py, tick_len, py), fill=(255, 255, 255, 160), width=1)
        draw.line((width - 1 - tick_len, py, width - 1, py), fill=(255, 255, 255, 160), width=1)

    # Major lines and edge labels at 0.1 .. 0.9
    for step_idx in range(1, 10):
        frac = step_idx / 10.0
        label = f"{frac:.1f}"
        px = min(max(int(round(frac * (width - 1))), 0), width - 1)
        py = min(max(int(round(frac * (height - 1))), 0), height - 1)

        # Vertical line (X)
        draw.line((px, 0, px, height - 1), fill=(0, 0, 0, 75), width=2)
        draw.line((px, 0, px, height - 1), fill=(235, 248, 255, 130), width=1)
        # Horizontal line (Y)
        draw.line((0, py, width - 1, py), fill=(0, 0, 0, 75), width=2)
        draw.line((0, py, width - 1, py), fill=(235, 248, 255, 130), width=1)

        bbox = draw.textbbox((0, 0), label, font=font)
        tw = max(14, bbox[2] - bbox[0])
        th = max(10, bbox[3] - bbox[1])
        pad_x, pad_y = 3, 1

        # Top X label
        lx = min(max(px - (tw // 2) - pad_x, 1), max(1, width - tw - 2 * pad_x - 2))
        ly = 2
        draw.rectangle((lx, ly, lx + tw + 2 * pad_x, ly + th + 2 * pad_y + 1), fill=(12, 16, 22, 180))
        draw.text((lx + pad_x, ly + pad_y - bbox[1]), label, fill=(255, 255, 255, 240), font=font)

        # Left Y label
        rx = 2
        ry = min(max(py - (th // 2) - pad_y, th + 2 * pad_y + 5), max(1, height - th - 2 * pad_y - 2))
        draw.rectangle((rx, ry, rx + tw + 2 * pad_x, ry + th + 2 * pad_y + 1), fill=(12, 16, 22, 180))
        draw.text((rx + pad_x, ry + pad_y - bbox[1]), label, fill=(255, 255, 255, 240), font=font)

    combined = Image.alpha_composite(base, overlay).convert("RGB")
    with io.BytesIO() as buf:
        combined.save(buf, format="JPEG", quality=92)
        return buf.getvalue()


def _safe_filename_token(value: object, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "")).strip("._-")
    return cleaned[:48] or fallback


def _render_debug_measure_image(
    rgb_jpeg: bytes,
    points: list[dict] = (),
    *,
    vectors: list[dict] = (),
    camera: str,
    call_id: int | str | None = None,
    batch_id: int | None = None,
) -> bytes:
    """Overlay model-selected measure points/vectors, labels, and a coordinate legend onto the camera RGB image."""
    with Image.open(io.BytesIO(rgb_jpeg)) as opened:
        base = opened.convert("RGB")

    font = _debug_font(13)
    width, height = base.size
    header_h = 22
    row_h = 18
    legend_h = header_h + row_h * max(1, len(points) + len(vectors)) + 8
    canvas = Image.new("RGB", (width, height + legend_h), (18, 22, 28))
    canvas.paste(base, (0, 0))
    draw = ImageDraw.Draw(canvas)

    occupied: list[tuple[int, int, int, int]] = []
    legend_rows: list[tuple[str, str]] = []

    def _draw_tag_box(anchor_x: int, anchor_y: int, tag: str, color: str) -> None:
        short_tag = tag[:28]
        bbox = draw.textbbox((0, 0), short_tag, font=font)
        box_w = max(28, (bbox[2] - bbox[0]) + 10)
        box_h = max(17, (bbox[3] - bbox[1]) + 6)
        label_x = min(max(anchor_x, 2), max(2, width - box_w - 2))
        label_y = min(max(anchor_y, 2), max(2, height - box_h - 2))
        for offset in range(0, height, box_h + 2):
            cand_y = (label_y + offset) % max(1, height - box_h - 1)
            rect = (label_x, cand_y, label_x + box_w, cand_y + box_h)
            if all(
                rect[2] + 2 <= ox1 or rect[0] >= ox2 + 2 or rect[3] + 2 <= oy1 or rect[1] >= oy2 + 2
                for ox1, oy1, ox2, oy2 in occupied
            ):
                label_y = cand_y
                break
        occupied.append((label_x, label_y, label_x + box_w, label_y + box_h))
        draw.rectangle((label_x, label_y, label_x + box_w, label_y + box_h), fill=(12, 16, 22), outline=color, width=1)
        draw.text((label_x + 5, label_y + 2), short_tag, fill="white", font=font)

    for idx, item in enumerate(points):
        xy = item.get("xy")
        if not isinstance(xy, (list, tuple)) or len(xy) != 2:
            continue
        x_norm, y_norm = float(xy[0]), float(xy[1])
        px = min(max(int(round(x_norm * (width - 1))), 0), width - 1)
        py = min(max(int(round(y_norm * (height - 1))), 0), height - 1)
        ok = item.get("status") == "ok"
        color = _DEBUG_POINT_COLORS[idx % len(_DEBUG_POINT_COLORS)] if ok else "#ff9500"
        point_idx = item.get("index", idx)
        raw_label = item.get("label")
        tag = f"P{point_idx}:{raw_label}" if raw_label else f"P{point_idx}"

        # High-contrast crosshair + ring at the exact selected pixel
        r = 8
        draw.ellipse((px - r - 1, py - r - 1, px + r + 1, py + r + 1), outline="white", width=3)
        draw.ellipse((px - r, py - r, px + r, py + r), outline=color, width=2)
        draw.line((px - r - 5, py, px + r + 5, py), fill="white", width=3)
        draw.line((px, py - r - 5, px, py + r + 5), fill="white", width=3)
        draw.line((px - r - 4, py, px + r + 4, py), fill=color, width=1)
        draw.line((px, py - r - 4, px, py + r + 4), fill=color, width=1)
        draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=color, outline="white")

        _draw_tag_box(px + 12, py - 24, tag, color)

        pos = item.get("position_m")
        depth = item.get("depth_m")
        if ok and isinstance(pos, (list, tuple)) and len(pos) == 3:
            depth_str = f"  d={depth:.3f}m" if isinstance(depth, (int, float)) else ""
            row_text = (
                f"{tag}  xy=[{x_norm:.3f},{y_norm:.3f}]  px=({px},{py})  "
                f"world=[{pos[0]:.4f},{pos[1]:.4f},{pos[2]:.4f}]m{depth_str}"
            )
        else:
            row_text = f"{tag}  xy=[{x_norm:.3f},{y_norm:.3f}]  px=({px},{py})  [{item.get('status', 'error')}]"
        legend_rows.append((color, row_text))

    color_offset = len(points)
    for idx, item in enumerate(vectors):
        p1 = item.get("point1")
        p2 = item.get("point2")
        if not isinstance(p1, (list, tuple)) or len(p1) != 2 or not isinstance(p2, (list, tuple)) or len(p2) != 2:
            continue
        x1, y1 = float(p1[0]), float(p1[1])
        x2, y2 = float(p2[0]), float(p2[1])
        px1 = min(max(int(round(x1 * (width - 1))), 0), width - 1)
        py1 = min(max(int(round(y1 * (height - 1))), 0), height - 1)
        px2 = min(max(int(round(x2 * (width - 1))), 0), width - 1)
        py2 = min(max(int(round(y2 * (height - 1))), 0), height - 1)
        ok = item.get("status") == "ok"
        color = _DEBUG_POINT_COLORS[(color_offset + idx) % len(_DEBUG_POINT_COLORS)] if ok else "#ff9500"
        vec_idx = item.get("index", idx)
        raw_label = item.get("label")
        tag = f"V{vec_idx}:{raw_label}" if raw_label else f"V{vec_idx}"

        draw.line((px1, py1, px2, py2), fill="white", width=4)
        draw.line((px1, py1, px2, py2), fill=color, width=2)
        draw.ellipse((px1 - 4, py1 - 4, px1 + 4, py1 + 4), fill=color, outline="white", width=1)
        dx_px, dy_px = px2 - px1, py2 - py1
        dist_px = math.hypot(dx_px, dy_px)
        if dist_px >= 3.0:
            ux, uy = dx_px / dist_px, dy_px / dist_px
            head_len = min(12.0, max(6.0, dist_px * 0.35))
            head_half_w = head_len * 0.45
            bx, by = px2 - ux * head_len, py2 - uy * head_len
            nx, ny = -uy * head_half_w, ux * head_half_w
            draw.polygon(
                ((px2, py2), (int(round(bx + nx)), int(round(by + ny))), (int(round(bx - nx)), int(round(by - ny)))),
                fill=color,
                outline="white",
            )
        else:
            draw.ellipse((px2 - 4, py2 - 4, px2 + 4, py2 + 4), fill=color, outline="white", width=1)

        _draw_tag_box(int(round((px1 + px2) / 2)) + 10, int(round((py1 + py2) / 2)) - 22, tag, color)

        length_m = item.get("length_m")
        direction = item.get("direction_world")
        yaw = item.get("yaw_deg")
        elev = item.get("elevation_deg")
        if (
            ok
            and isinstance(length_m, (int, float))
            and isinstance(direction, (list, tuple))
            and len(direction) == 3
            and isinstance(yaw, (int, float))
            and isinstance(elev, (int, float))
        ):
            row_text = (
                f"{tag}  [{x1:.3f},{y1:.3f}]->[{x2:.3f},{y2:.3f}]  "
                f"len={length_m:.4f}m  dir=[{direction[0]:.3f},{direction[1]:.3f},{direction[2]:.3f}]  "
                f"yaw={yaw:.1f}° elev={elev:.1f}°"
            )
        else:
            row_text = f"{tag}  [{x1:.3f},{y1:.3f}]->[{x2:.3f},{y2:.3f}]  [{item.get('status', 'error')}]"
        legend_rows.append((color, row_text))

    # Bottom legend panel
    draw.line((0, height, width, height), fill=(56, 68, 82), width=1)
    meta = f"measure debug | camera={camera}"
    if batch_id is not None:
        meta += f" | batch={batch_id}"
    if call_id is not None:
        meta += f" | call={call_id}"
    draw.text((8, height + 4), meta, fill=(139, 148, 158), font=font)
    for row_idx, (color, text) in enumerate(legend_rows):
        y0 = height + header_h + row_idx * row_h
        draw.rectangle((8, y0 + 3, 16, y0 + 11), fill=color, outline="white")
        draw.text((22, y0), text, fill=(230, 237, 243), font=font)

    with io.BytesIO() as buf:
        canvas.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

PLAN_ITEM_SCHEMA = object_schema(
    {
        "goal": TEXT,
        "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
    },
    ("goal", "status"),
)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    schema: dict
    handler: Callable


def valid_skill_name(name: str) -> bool:
    return len(name) <= MAX_SKILL_NAME_LENGTH and SKILL_NAME.fullmatch(name) is not None


def load_skills(directory: Path | None, events) -> dict[str, str]:
    target = directory if directory is not None else SKILLS_DIR
    skills: dict[str, str] = {}
    try:
        if target.is_symlink():
            raise OSError("skill directory is a symbolic link")
        paths = sorted(target.iterdir())
    except FileNotFoundError:
        return skills
    except OSError:
        events.warn("skill_read_failed", "无法读取本地 skill 目录")
        return skills
    for path in paths:
        if (
            path.suffix != ".md"
            or not valid_skill_name(path.stem)
            or path.is_symlink()
            or not path.is_file()
        ):
            continue
        try:
            content = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeError):
            events.warn("skill_read_failed", f"无法读取本地 skill {path.stem}")
            continue
        if content.strip():
            skills[path.stem] = content
    return skills


def _write_skill_file(directory: Path, path: Path, content: str) -> None:
    directory.mkdir(exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as output:
            temporary = Path(output.name)
            output.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def build_tool_specs(
    static_info: dict | None,
    *,
    supports_locate: bool = True,
    supports_get_info: bool = False,
    supports_measure: bool = False,
    supports_wait: bool = False,
    enabled_tools: dict[str, bool] | None = None,
) -> dict[str, ToolSpec]:
    """Build harness tool specifications: 4 mandatory core tools + switchable optional tools."""
    info = static_info or {}
    switches = {**TOOLS_DEFAULTS, **(enabled_tools or {})}

    def is_enabled(name: str) -> bool:
        return bool(switches.get(name, True))

    arms_raw = info.get("arms")
    arm_names = list(arms_raw.keys()) if isinstance(arms_raw, dict) else (list(arms_raw) if isinstance(arms_raw, list) else [])
    dual_arm = len(arm_names) > 1

    cameras_raw = info.get("cameras")
    camera_names = (
        list(cameras_raw.keys())
        if isinstance(cameras_raw, dict)
        else (list(cameras_raw) if isinstance(cameras_raw, list) else [])
    )
    default_camera = info.get("default_camera") or (camera_names[0] if camera_names else None)

    if camera_names:
        camera_property: dict = {"type": "string", "enum": camera_names}
        if default_camera in camera_names:
            camera_property["default"] = default_camera
    else:
        camera_property = dict(TEXT)

    if dual_arm:
        arm_property: dict = {"arm": {"type": "string", "enum": arm_names}}
        arm_required = ("arm",)
        arm_argument = f"`arm` is required ({'/'.join(arm_names)}). "
        move_constraint = "Must satisfy workspace, IK, and multi-arm collision avoidance constraints. "
    elif len(arm_names) == 1:
        arm_property = {"arm": {"type": "string", "enum": arm_names}}
        arm_required = ()
        arm_argument = ""
        move_constraint = "Must satisfy workspace and IK constraints. "
    else:
        arm_property = {"arm": dict(TEXT)}
        arm_required = ()
        arm_argument = ""
        move_constraint = "Must satisfy workspace and kinematic constraints. "

    relative_angles = {**vector_schema(3), "items": {"type": "number", "minimum": -180, "maximum": 180}}
    relative = object_schema({"frame": {"enum": ["tcp", "world"]}, "euler_deg": relative_angles}, ("frame", "euler_deg"))
    relative_translation = object_schema(
        {"frame": {"enum": ["tcp", "world"]}, "delta_m": vector_schema(3)},
        ("frame", "delta_m"),
    )
    cam_hint = f" (default `{default_camera}`)" if default_camera else ""

    specs: list[ToolSpec] = [
        ToolSpec(
            "show",
            f"Capture an RGB image from the selected camera{cam_hint}, returning `status`, `camera`, and the image. "
            "When `grid=true`, overlays a 0..1 normalized coordinate grid and ticks (top-left [0,0], bottom-right [1,1]) for reading image point coordinates.",
            object_schema({"camera": camera_property, "grid": {"type": "boolean", "default": False}}),
            ToolDispatcher._run_show,
        ),
    ]
    if supports_locate:
        specs.append(
            ToolSpec(
                "locate",
                f"Match and estimate the 3D pose and visible point-cloud bounding box of visible object(s) using the selected camera{cam_hint} "
                "(center `position_m`, principal axes `euler_deg`, local extents along principal axes `size_local_m`; under occlusion or top-down views, the center may bias toward the visible surface). "
                "`status` is one of `found` (may contain multiple matches) / `partial` (with `unresolved`) / `ambiguous` (candidates) / `not_found` (empty). "
                "Switch cameras and retry if occluded or visible points are insufficient; calling in the same step as `show` shares the same frame. " + LOCATE_QUERY_HINT,
                object_schema(
                    {"query": TEXT, "camera": camera_property},
                    ("query",),
                ),
                ToolDispatcher._run_locate,
            )
        )
    specs.extend([
        ToolSpec(
            "move",
            "Execute a single TCP target pose. "
            + arm_argument
            + "Specify at least one of `position_m`, `relative_translation` (mutually exclusive with `position_m`, supports tcp/world `delta_m`), "
            "`euler_deg`, or `relative_rotation` (mutually exclusive with `euler_deg`); omitted components keep measured values. "
            + move_constraint
            + "Free motion defaults to `path=auto` (prefers straight line, falls back to joint path if needed); use `line` for contact, carrying, same-step gripper motion, relative translation/rotation, approaching, descending, and lifting. "
            "`speed_scale` (0.1..1.0, default 1.0) slows motion for careful pouring or precision insertion. "
            "Receipt contains `actual` and `path`; on approximate/unreached/failed moves, also includes `target`, `planned` (if different from `target`), errors, `note`, or `alternatives`.",
            object_schema(
                {
                    "position_m": nullable_schema(vector_schema(3)),
                    "relative_translation": nullable_schema(relative_translation),
                    "euler_deg": nullable_schema(vector_schema(3)),
                    "relative_rotation": nullable_schema(relative),
                    "path": {"enum": ["auto", "line", "joint"]},
                    "speed_scale": {"type": "number", "minimum": 0.1, "maximum": 1.0, "default": 1.0},
                    **arm_property,
                },
                arm_required,
            ),
            ToolDispatcher._run_action,
        ),
        ToolSpec(
            "grip",
            "Holds TCP stationary when called alone, or executes synchronously with a same-step `move` on the same arm; "
            "drives gripper opening to `opening_m` (within device range)—set smaller than target width when grasping to apply clamping force. "
            + arm_argument
            + "Receipt contains `status`, `measured_opening_m`, and `contact` (plus `drive_target_opening_m` when obstructed).",
            object_schema({"opening_m": {"type": "number"}, **arm_property}, ("opening_m", *arm_required)),
            ToolDispatcher._run_action,
        ),
    ])

    if supports_measure and is_enabled("measure"):
        norm_coord = {"type": "number", "minimum": 0, "maximum": 1}
        norm_xy = {"type": "array", "items": norm_coord, "minItems": 2, "maxItems": 2}
        measure_point = object_schema(
            {
                "xy": norm_xy,
                "label": {"type": "string", "minLength": 1, "maxLength": 64},
            },
            ("xy",),
        )
        measure_vector = object_schema(
            {
                "point1": norm_xy,
                "point2": norm_xy,
                "label": {"type": "string", "minLength": 1, "maxLength": 64},
            },
            ("point1", "point2"),
        )
        specs.append(
            ToolSpec(
                "measure",
                f"Measure 3D geometry at normalized 2D image coordinates (0..1, top-left [0,0], bottom-right [1,1], +x right, +y down) from the latest `show` frame of the selected camera{cam_hint}. "
                "`points` and `vectors` are both optional, at least one required: "
                "`points` (1–16 items, {xy, label?}) returns world coordinates `position_m`, `depth_m`, and camera-facing surface normal `normal_world` (ideal for rims, slots, holes, and placement spots); "
                "`vectors` (1–16 items, {point1, point2, label?}) returns both endpoint world positions `point1_position_m`/`point2_position_m`, plus `point1->point2` displacement `delta_m`, 3D distance `length_m`, unit direction `direction_world`, `yaw_deg` (CCW from world +X in XY plane, -180..180), and `elevation_deg` (above horizontal, +Z positive, -90..90). "
                "Items return in request order (`status` included only for non-ok items). `annotate` defaults to false; do not enable unless necessary (only set to true when point placement is uncertain or suspected to be offset and requires a marked verification image). "
                "After robot motion, call `show` first to obtain a fresh observation before calling `measure`.",
                object_schema(
                    {
                        "camera": camera_property,
                        "points": {"type": "array", "items": measure_point, "minItems": 1, "maxItems": 16},
                        "vectors": {"type": "array", "items": measure_vector, "minItems": 1, "maxItems": 16},
                        "annotate": {"type": "boolean", "default": False},
                    },
                ),
                ToolDispatcher._run_measure,
            )
        )

    if supports_wait and is_enabled("wait"):
        specs.append(
            ToolSpec(
                "wait",
                "Hold current arm positions stationary for `seconds` (0.05–10.0 s) to wait for pouring liquid to flow, swaying objects to settle, or physics to stabilize; "
                "returns `waited_s` and latest `state`.",
                object_schema(
                    {"seconds": {"type": "number", "minimum": 0.05, "maximum": 10.0}},
                    ("seconds",),
                ),
                ToolDispatcher._run_wait,
            )
        )

    if supports_get_info and is_enabled("get_info"):
        specs.append(
            ToolSpec(
                "get_info",
                "Query live arm state on demand (TCP pose, gripper opening, and contact state; static device parameters are already in the system prompt).",
                object_schema({"scope": {"type": "string", "enum": ["state"], "default": "state"}}),
                ToolDispatcher._run_get_info,
            )
        )

    if is_enabled("update_plan"):
        specs.append(
            ToolSpec(
                "update_plan",
                "Optional local task checklist tool. Skip for simple single-step tasks; "
                "for multi-stage, multi-object, or dual-arm tasks, overwrite `items` as needed (each with a concise `goal` and `status=pending|in_progress|completed`), "
                "or pass an empty array to clear. Can be called in the same batch as observation or action tools.",
                object_schema({"items": {"type": "array", "items": PLAN_ITEM_SCHEMA, "maxItems": 32}}, ("items",)),
                ToolDispatcher._run_update_plan,
            )
        )

    if is_enabled("edit_skill"):
        skill_name = {"type": "string", "pattern": SKILL_NAME.pattern, "maxLength": MAX_SKILL_NAME_LENGTH}
        skill_schema = {
            "oneOf": [
                object_schema(
                    {"operation": {"enum": ["write"]}, "name": skill_name, "content": TEXT},
                    ("operation", "name", "content"),
                ),
                object_schema({"operation": {"enum": ["delete"]}, "name": skill_name}, ("operation", "name")),
            ]
        }
        specs.append(
            ToolSpec(
                "edit_skill",
                "Manage local skills; `name` allows only lowercase letters, digits, hyphens, and underscores (no extension, e.g. `verify-contact`). "
                "`write` creates or replaces the full body (requires `content` stating applicability, criteria, and failure handling); "
                "`delete` removes the entry. Skill content must be reusable robot operating knowledge without scene names, task goals, instance IDs, absolute coordinates, snapshots, or credentials; prefer updating an existing matching skill.",
                skill_schema,
                ToolDispatcher._run_edit_skill,
            )
        )

    return {spec.name: spec for spec in specs}


class HarnessToolSuite:
    """Own harness tool specifications, local skill directory, and dispatcher factory."""

    def __init__(
        self,
        bridge: RobotBridge,
        events,
        *,
        static_info: dict | None = None,
        full_feedback: bool = False,
        tool_switches: dict[str, bool] | None = None,
        skills_dir: Path | None = None,
        debug: bool = False,
        debug_dir: Path | None = None,
    ):
        self.bridge = bridge
        self.events = events
        self.static_info = static_info or {}
        self.full_feedback = full_feedback
        self.tool_switches = {**TOOLS_DEFAULTS, **(tool_switches or {})}
        self.skills_dir = skills_dir if skills_dir is not None else SKILLS_DIR
        self.debug = bool(debug)
        self.debug_dir = debug_dir if debug_dir is not None else DEBUG_MEASURE_DIR
        caps = self.static_info.get("capabilities") or {}
        self.supports_locate = bool(getattr(bridge, "supports_locate", True) and caps.get("locate", True))
        self.can_fetch_state = bool(bridge.supports_get_info and caps.get("get_info", True))
        self.supports_get_info = bool(self.can_fetch_state and self.tool_switches.get("get_info", True))
        self.supports_measure = bool(
            bridge.supports_measure and caps.get("measure", True) and self.tool_switches.get("measure", True)
        )
        self.supports_wait = bool(
            getattr(bridge, "supports_wait", True) and caps.get("wait", True) and self.tool_switches.get("wait", True)
        )
        arms = self.static_info.get("arms") or {}
        self.dual_arm = len(arms) > 1
        self.default_camera = self.static_info.get("default_camera")
        self.specs = build_tool_specs(
            self.static_info,
            supports_locate=self.supports_locate,
            supports_get_info=self.supports_get_info,
            supports_measure=self.supports_measure,
            supports_wait=self.supports_wait,
            enabled_tools=self.tool_switches,
        )

    def load_skills(self) -> dict[str, str]:
        return load_skills(self.skills_dir, self.events)

    def for_task(self, task_id: str | None = None) -> ToolDispatcher:
        return ToolDispatcher(self, task_id=task_id)


class ToolDispatcher:
    """Task-local timeline scheduler, full-task idempotency cache, and bridge adapter."""

    def __init__(self, suite: HarnessToolSuite, task_id: str | None = None):
        self.suite = suite
        self.bridge = suite.bridge
        self.events = suite.events
        self.specs = suite.specs
        self.full_feedback = suite.full_feedback
        self.default_camera = suite.default_camera
        self.can_fetch_state = suite.can_fetch_state
        self.supports_get_info = suite.supports_get_info
        self.skills_dir = suite.skills_dir
        self.debug = suite.debug
        self.debug_dir = suite.debug_dir
        self.task_id: str | None = task_id

        self._call_seq = 0
        self._last_show_images: dict[str, bytes] = {}
        self.last_debug_measure_path: Path | None = None
        self.receipts: dict[int, tuple[ToolCall, tuple[dict, tuple[bytes, ...]]]] = {}
        self.batch_receipts: dict[int, tuple[object, tuple[dict, tuple[bytes, ...]], tuple[int | None, ...], tuple[int | None, ...]]] = {}
        self.last_batch_call_ids: tuple[int | None, ...] = ()
        self.last_batch_image_call_ids: tuple[int | None, ...] = ()
        self.in_progress_calls: set[int] = set()
        self.in_progress_batches: set[int] = set()
        self._pending_warnings: list[dict] = []
        self.calls = 0
        self.actions = 0
        self.emergency_stopped = False

    def next_call_id(self) -> int:
        self._call_seq += 1
        return self._call_seq

    def _bridge_task_id(self, context: dict | None = None) -> str | None:
        if self.task_id is not None:
            return self.task_id
        if context and context.get("task_id"):
            return context["task_id"]
        return None

    def _buffer_result_warnings(self, res) -> None:
        for w in getattr(res, "warnings", ()) or ():
            if w not in self._pending_warnings:
                self._pending_warnings.append(w)
        payload = getattr(res, "payload", None)
        if isinstance(payload, dict) and isinstance(payload.get("warnings"), list):
            for w in payload["warnings"]:
                if w not in self._pending_warnings:
                    self._pending_warnings.append(w)

    def capture_main_view(self, task_id: str | None = None) -> tuple[bytes, ...]:
        """Capture the default camera view via bridge.show()."""
        res = self.bridge.show(self.default_camera, task_id=task_id or self.task_id)
        self._buffer_result_warnings(res)
        if res.payload.get("status") != "ok":
            return ()
        cam = res.payload.get("camera") or self.default_camera
        if cam and res.images:
            self._last_show_images[cam] = res.images[0]
        return res.images

    def fetch_state(self, task_id: str | None = None) -> dict | None:
        """Fetch current dynamic robot state via bridge.get_info('state') when supported."""
        if not self.can_fetch_state:
            return None
        res = self.bridge.get_info("state", task_id=task_id or self.task_id)
        self._buffer_result_warnings(res)
        if res.payload.get("status") != "ok":
            return None
        return res.payload.get("state")

    def take_warnings(self) -> list[dict]:
        merged = list(self._pending_warnings)
        self._pending_warnings.clear()
        for w in self.bridge.poll_warnings():
            if w not in merged:
                merged.append(w)
        return merged

    # --- Tool handlers ---

    def _run_show(self, call: ToolCall, args: dict, context: dict):
        res = self.bridge.show(
            args.get("camera"),
            call_id=call.call_id,
            batch_id=call.batch_id,
            step=call.step,
            task_id=self._bridge_task_id(context),
        )
        payload = res.payload
        images = res.images
        if payload.get("status") == "ok" and images:
            cam = payload.get("camera") or args.get("camera") or self.default_camera
            if cam:
                self._last_show_images[cam] = images[0]
            if bool(args.get("grid", False)):
                try:
                    overlaid = _render_grid_overlay(images[0])
                except Exception:
                    overlaid = images[0]
                images = (overlaid, *images[1:])
                payload = {**payload, "grid": True}
        return payload, images, res.warnings

    def _run_locate(self, call: ToolCall, args: dict, context: dict):
        res = self.bridge.locate(
            args["query"],
            camera=args.get("camera"),
            call_id=call.call_id,
            batch_id=call.batch_id,
            step=call.step,
            task_id=self._bridge_task_id(context),
        )
        return res.payload, res.images, res.warnings

    def _save_debug_measure(self, call: ToolCall, camera: str, payload: dict, res_images: tuple[bytes, ...]) -> None:
        if not self.debug or payload.get("status") not in ("ok", "partial"):
            return
        points = payload.get("points") if isinstance(payload.get("points"), list) else []
        vectors = payload.get("vectors") if isinstance(payload.get("vectors"), list) else []
        if not points and not vectors:
            return
        base_jpeg = self._last_show_images.get(camera) or (res_images[0] if res_images else None)
        if not base_jpeg:
            return
        try:
            rendered = _render_debug_measure_image(
                base_jpeg,
                points,
                vectors=vectors,
                camera=camera,
                call_id=call.call_id,
                batch_id=call.batch_id,
            )
            self.debug_dir.mkdir(parents=True, exist_ok=True)
            task_tok = _safe_filename_token(self.task_id, "task")
            cam_tok = _safe_filename_token(camera, "cam")
            batch_part = f"b{call.batch_id}_" if call.batch_id is not None else ""
            out_path = self.debug_dir / f"{task_tok}_{batch_part}c{call.call_id}_{cam_tok}.jpg"
            out_path.write_bytes(rendered)
            latest_tmp = self.debug_dir / ".latest.jpg.tmp"
            latest_tmp.write_bytes(rendered)
            os.replace(latest_tmp, self.debug_dir / "latest.jpg")
            self.last_debug_measure_path = out_path
        except Exception as exc:
            if hasattr(self.events, "debug_line"):
                self.events.debug_line(f"[DEBUG] measure 点位图保存失败 · {exc}")
            return
        try:
            display_path = str(out_path.relative_to(ROOT))
        except ValueError:
            display_path = str(out_path)
        summary_parts = []
        for idx, pt in enumerate(points):
            tag = pt.get("label") or f"P{pt.get('index', idx)}"
            xy = pt.get("xy") or []
            xy_str = f"[{xy[0]:.3f},{xy[1]:.3f}]" if len(xy) == 2 else str(xy)
            if pt.get("status") == "ok" and isinstance(pt.get("position_m"), (list, tuple)) and len(pt["position_m"]) == 3:
                p = pt["position_m"]
                summary_parts.append(f"{tag}{xy_str}->({p[0]:.4f},{p[1]:.4f},{p[2]:.4f})m")
            else:
                summary_parts.append(f"{tag}{xy_str}->{pt.get('status', 'error')}")
        for idx, vec in enumerate(vectors):
            tag = vec.get("label") or f"V{vec.get('index', idx)}"
            p1 = vec.get("point1") or []
            p2 = vec.get("point2") or []
            pair_str = (
                f"[{p1[0]:.3f},{p1[1]:.3f}]->[{p2[0]:.3f},{p2[1]:.3f}]"
                if len(p1) == 2 and len(p2) == 2
                else f"{p1}->{p2}"
            )
            if (
                vec.get("status") == "ok"
                and isinstance(vec.get("length_m"), (int, float))
                and isinstance(vec.get("yaw_deg"), (int, float))
                and isinstance(vec.get("elevation_deg"), (int, float))
            ):
                summary_parts.append(
                    f"{tag}{pair_str}->len={vec['length_m']:.4f}m,yaw={vec['yaw_deg']:.1f}°,elev={vec['elevation_deg']:.1f}°"
                )
            else:
                summary_parts.append(f"{tag}{pair_str}->{vec.get('status', 'error')}")
        if hasattr(self.events, "debug_line"):
            self.events.debug_line(
                f"[DEBUG] measure 点位可视化 · {display_path} · {'; '.join(summary_parts)}"
            )

    def _run_measure(self, call: ToolCall, args: dict, context: dict):
        points = args.get("points")
        vectors = args.get("vectors")
        if not points and not vectors:
            raise BridgeToolError("invalid_arguments", "At least one of `points` or `vectors` must be provided")
        res = self.bridge.measure(
            points,
            camera=args.get("camera"),
            vectors=vectors,
            annotate=bool(args.get("annotate", False)),
            call_id=call.call_id,
            batch_id=call.batch_id,
            step=call.step,
            task_id=self._bridge_task_id(context),
        )
        cam = res.payload.get("camera") or args.get("camera") or self.default_camera or "camera"
        self._save_debug_measure(call, cam, res.payload, res.images)
        return res.payload, res.images, res.warnings

    def _run_wait(self, call: ToolCall, args: dict, context: dict):
        res = self.bridge.wait(
            args["seconds"],
            call_id=call.call_id,
            batch_id=call.batch_id,
            step=call.step,
            task_id=self._bridge_task_id(context),
        )
        return res.payload, res.images, res.warnings

    def _run_get_info(self, call: ToolCall, args: dict, context: dict):
        res = self.bridge.get_info(
            args.get("scope", "state"),
            call_id=call.call_id,
            batch_id=call.batch_id,
            step=call.step,
            task_id=self._bridge_task_id(context),
        )
        return res.payload, res.images, res.warnings

    def _run_update_plan(self, _call: ToolCall, args: dict, context: dict):
        previous = list(context.get("plan") or ())
        plan = [{"goal": item["goal"], "status": item["status"]} for item in args["items"]]
        context["plan"] = plan
        self.events.plan_updated(context, previous)
        completed = sum(1 for item in plan if item["status"] == "completed")
        return {"status": "ok", "items": len(plan), "completed": completed}, (), ()

    def _run_edit_skill(self, _call: ToolCall, args: dict, context: dict):
        operation, name = args["operation"], args["name"]
        if not valid_skill_name(name):
            raise BridgeToolError("invalid_skill_name", "Skill name may only contain lowercase letters, digits, hyphens, and underscores")
        directory = self.skills_dir
        path = directory / f"{name}.md"
        if directory.is_symlink() or path.is_symlink() or (path.exists() and not path.is_file()):
            raise BridgeToolError("invalid_skill_path", "Skill path must be a regular Markdown file inside the local skills directory")
        try:
            if operation == "delete":
                path.unlink()
                context.get("skills", {}).pop(name, None)
            else:
                content = args["content"]
                if not content.strip():
                    raise BridgeToolError("empty_skill", "Skill content cannot be empty")
                if not content.endswith("\n"):
                    content += "\n"
                _write_skill_file(directory, path, content)
                if "skills" in context:
                    context["skills"][name] = content
        except FileNotFoundError as exc:
            if operation == "delete":
                raise BridgeToolError("skill_not_found", f"Local skill `{name}` not found") from exc
            raise BridgeToolError("skill_write_failed", f"Failed to save local skill `{name}`") from exc
        except (OSError, UnicodeError) as exc:
            raise BridgeToolError("skill_write_failed", f"Failed to complete local skill operation for `{name}`") from exc
        return {"status": "ok", "operation": operation, "name": name}, (), ()

    def _run_action(self, call: ToolCall, args: dict, context: dict):
        cmd = ActionCommand(call.call_id, call.name, args, batch_id=call.batch_id, step=call.step)
        res = self.bridge.execute_actions(
            [cmd], batch_id=call.batch_id, step=call.step, task_id=self._bridge_task_id(context)
        )[0]
        if res.payload.get("executed", "full") != "none":
            self.actions += 1
        return res.payload, res.images, res.warnings

    # --- Single & batch dispatch ---

    def dispatch(self, call: ToolCall, context: dict) -> tuple[dict, tuple[bytes, ...]]:
        self.bridge.check_abort()
        if call.call_id in self.in_progress_calls:
            raise BridgeUnknownExecution("Call already started without a receipt; execution state is unknown")
        if call.call_id in self.receipts:
            previous, reply = self.receipts[call.call_id]
            if call != previous:
                return error_payload("call_id_conflict", "Arguments for this call_id differ from the previous call"), ()
            return reply
        self.calls += 1
        action = call.name in ("move", "grip")
        warnings: tuple[dict, ...] = ()
        try:
            if not isinstance(call.name, str) or call.name not in self.specs:
                raise BridgeToolError("unknown_tool", "Tool is not registered")
            spec = self.specs[call.name]
            validate(call.arguments, spec.schema)
            if call.name == "measure" and not call.arguments.get("points") and not call.arguments.get("vectors"):
                raise BridgeToolError("invalid_arguments", "At least one of `points` or `vectors` must be provided")
            log_args = call.arguments
            if call.name in ("show", "locate", "measure") and "camera" not in log_args and self.default_camera:
                log_args = {**log_args, "camera": self.default_camera}
            self.events.tool_call(call.call_id, call.step, call.name, log_args, batch_id=call.batch_id)
            if action:
                self.in_progress_calls.add(call.call_id)
            outcome = spec.handler(self, call, call.arguments, context)
            if len(outcome) == 3:
                result, images, warnings = outcome
            else:
                result, images = outcome
        except (ValueError, OverflowError) as exc:
            code = getattr(exc, "code", "invalid_arguments")
            result, images = error_payload(code, str(exc)), ()
            if action:
                result.update(executed="none", arguments=call.arguments)
        except (BridgeUserStop, BridgeTaskTimeout, BridgeControlFault, KeyboardInterrupt) as exc:
            self.events.warn_tool_error(call.call_id, call.name, error_payload(type(exc).__name__, str(exc) or "用户中断"))
            raise
        all_warnings = list(warnings)
        payload_warnings = result.get("warnings") if isinstance(result, dict) else None
        if isinstance(payload_warnings, list):
            for w in payload_warnings:
                if w not in all_warnings:
                    all_warnings.append(w)
        if all_warnings:
            context.setdefault("_step_warnings", []).extend(all_warnings)
        self.receipts[call.call_id] = (call, (result, images))
        self.in_progress_calls.discard(call.call_id)
        self.events.tool_result(call.call_id, call.name, result, image_count=len(images), warnings=tuple(all_warnings))
        return result, images

    def dispatch_batch(self, batch, context: dict, *, before_step=None) -> tuple[dict, tuple[bytes, ...]]:
        self.bridge.check_abort()
        if batch.batch_id in self.in_progress_batches:
            raise BridgeUnknownExecution("Batch already started without a receipt; execution state is unknown")
        if batch.batch_id in self.batch_receipts:
            previous, reply, call_ids, image_call_ids = self.batch_receipts[batch.batch_id]
            if batch != previous:
                return error_payload("call_id_conflict", "Arguments for this batch_id differ from the previous batch"), ()
            self.last_batch_call_ids = call_ids
            self.last_batch_image_call_ids = image_call_ids
            return reply
        call_ids: tuple[int | None, ...] = tuple(None for _ in batch.tools)
        image_call_ids: tuple[int | None, ...] = ()
        try:
            groups = self.validate_timeline(batch.tools)
        except (ProtocolError, BridgeToolError) as exc:
            code = getattr(exc, "code", "invalid_arguments")
            self.events.warn(code, f"batch={batch.batch_id} · {exc}")
            err = error_payload(code, str(exc))
            if self.debug and hasattr(self.events, "debug_line"):
                self.events.debug_line(
                    f"[DEBUG] 批次校验失败 · batch={batch.batch_id} · tools={compact(round_positions(batch.tools))} · result={compact(err)}"
                )
            reply = (err, ())
        else:
            self.in_progress_batches.add(batch.batch_id)
            try:
                reply, call_ids, image_call_ids = self.run_timeline(batch, groups, context, before_step=before_step)
            finally:
                self.in_progress_batches.discard(batch.batch_id)
        self.batch_receipts[batch.batch_id] = (batch, reply, call_ids, image_call_ids)
        self.last_batch_call_ids = call_ids
        self.last_batch_image_call_ids = image_call_ids
        for report in reply[0].get("feedback", ()):
            if report["name"] == "locate":
                self.events.locate_receipt(report["call_id"], report)
        return reply

    def validate_timeline(self, calls: list[dict]):
        validate({"tools": calls}, TOOL_BATCH_SCHEMA)
        groups = []
        for step, group in groupby(enumerate(calls), key=lambda row: row[1]["steps"]):
            if step != len(groups):
                raise BridgeToolError("invalid_timeline", "`steps` must start at 0 and increment contiguously by group")
            entries = list(group)
            actions = set()
            for index, item in entries:
                tool, arguments = item["name"], item["arguments"]
                if tool not in self.specs:
                    raise BridgeToolError("unknown_tool", f"Tool at index {index} is not registered: {tool}")
                validate(arguments, self.specs[tool].schema)
                if tool == "measure" and not arguments.get("points") and not arguments.get("vectors"):
                    raise BridgeToolError("invalid_arguments", "At least one of `points` or `vectors` must be provided")
                if tool not in ("move", "grip"):
                    continue
                arm = arguments.get("arm")
                key = (arm, tool)
                if key in actions:
                    raise BridgeToolError("conflicting_actions", "Conflicting robot actions in the same step")
                actions.add(key)
            groups.append(entries)
        return groups

    def run_timeline(
        self, batch, groups, context: dict, *, before_step=None
    ) -> tuple[tuple[dict, tuple[bytes, ...]], tuple[int | None, ...], tuple[int | None, ...]]:
        feedback: list[dict] = []
        images: list[bytes] = []
        image_call_ids: list[int | None] = []
        call_ids: list[int | None] = [None] * len(batch.tools)
        last_step = -1
        for step, entries in enumerate(groups):
            if before_step is not None and before_step():
                break
            last_step = step
            actions: list[tuple[int, ToolCall]] = []
            other_calls: list[tuple[int, ToolCall]] = []
            step_calls: dict[int, ToolCall] = {}
            for index, item in entries:
                call = ToolCall(self.next_call_id(), item["name"], item["arguments"], batch_id=batch.batch_id, step=step)
                call_ids[index] = call.call_id
                step_calls[index] = call
                (actions if call.name in ("move", "grip") else other_calls).append((index, call))
            replies: dict[int, tuple[dict, tuple[bytes, ...]]] = {}
            step_warnings: list[dict] = []
            step_context = {**context, "_step_warnings": step_warnings}
            has_bridge_calls = bool(actions) or any(call.name not in LOCAL_TOOLS for _, call in other_calls)
            shared_snapshot = any(call.name in ("show", "locate") for _, call in other_calls)
            step_open = False
            in_flight_exc: BaseException | None = None
            if has_bridge_calls:
                self.bridge.begin_step(batch.batch_id, step, shared_snapshot=shared_snapshot)
                step_open = True
            try:
                for pos, (index, call) in enumerate(other_calls):
                    if call.name == "wait" and step_open and shared_snapshot:
                        # `wait` advances physical time/action_version; close any pre-wait shared snapshot.
                        self.bridge.end_step()
                        step_open = False
                        res_payload, res_images = self.dispatch(call, step_context)
                        replies[index] = (res_payload, res_images)
                        remaining = other_calls[pos + 1 :]
                        if actions or any(c.name not in LOCAL_TOOLS for _, c in remaining):
                            next_shared = any(c.name in ("show", "locate") for _, c in remaining)
                            self.bridge.begin_step(batch.batch_id, step, shared_snapshot=next_shared)
                            step_open = True
                        continue
                    res_payload, res_images = self.dispatch(call, step_context)
                    replies[index] = (res_payload, res_images)
                    if call.name == "update_plan" and "plan" in step_context:
                        context["plan"] = step_context["plan"]

                steered = bool(actions and other_calls and before_step is not None and before_step())

                if (
                    actions
                    and not steered
                    and not step_warnings
                    and not any(result["status"] == "error" for result, _ in replies.values())
                ):
                    commands = []
                    for _, call in actions:
                        self.calls += 1
                        self.events.tool_call(call.call_id, step, call.name, call.arguments, batch_id=batch.batch_id)
                        commands.append(
                            ActionCommand(call.call_id, call.name, call.arguments, batch_id=batch.batch_id, step=step)
                        )
                    try:
                        action_results = self.bridge.execute_actions(
                            commands,
                            batch_id=batch.batch_id,
                            step=step,
                            task_id=self._bridge_task_id(context),
                        )
                    except (BridgeUserStop, BridgeTaskTimeout, BridgeControlFault, KeyboardInterrupt) as exc:
                        for _, call in actions:
                            self.events.warn_tool_error(
                                call.call_id, call.name, error_payload(type(exc).__name__, str(exc) or "用户中断")
                            )
                        raise
                    for (index, call), tool_result in zip(actions, action_results):
                        if tool_result.payload.get("executed", "full") != "none":
                            self.actions += 1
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
                        self.events.tool_result(
                            call.call_id,
                            call.name,
                            tool_result.payload,
                            image_count=len(tool_result.images),
                            warnings=tuple(item_warnings),
                        )
                        replies[index] = (tool_result.payload, tool_result.images)
            except BaseException as exc:
                in_flight_exc = exc
                raise
            finally:
                if step_open and not isinstance(
                    in_flight_exc, (BridgeUserStop, BridgeTaskTimeout, BridgeControlFault, KeyboardInterrupt)
                ):
                    try:
                        self.bridge.end_step()
                    except Exception:
                        if in_flight_exc is None:
                            raise

            failed = False
            for index, item in entries:
                if index not in replies:
                    continue
                result, attachments = replies[index]
                failed |= result.get("status") == "error"
                if self.full_feedback or item.get("feed", True) or result.get("status") in ("error", "aborted"):
                    details = compact_tool_feedback(item["name"], round_positions(result))
                    if "warnings" in details:
                        for w in details.pop("warnings"):
                            if w not in step_warnings:
                                step_warnings.append(w)
                    report = {"call_id": step_calls[index].call_id, "step": step, "name": item["name"], **details}
                    if "arm" in item["arguments"]:
                        report["arm"] = item["arguments"]["arm"]
                    feedback.append(report)
                    if attachments:
                        images.extend(attachments)
                        image_call_ids.extend([step_calls[index].call_id] * len(attachments))

            unique_warnings: list[dict] = []
            for w in step_warnings:
                if w not in unique_warnings:
                    unique_warnings.append(w)

            if failed:
                failure = next(item for item in feedback if item.get("status") == "error")
                outcome: dict = {
                    "status": "error",
                    "code": failure.get("code", "tool_error"),
                    "stopped_at_step": step,
                    "feedback": feedback,
                }
                if unique_warnings:
                    outcome["warnings"] = unique_warnings
                return (outcome, tuple(images)), tuple(call_ids), tuple(image_call_ids)
            if unique_warnings:
                return (
                    (
                        {
                            "status": "warning",
                            "warnings": unique_warnings,
                            "stopped_at_step": step,
                            "feedback": feedback,
                        },
                        tuple(images),
                    ),
                    tuple(call_ids),
                    tuple(image_call_ids),
                )
            if steered:
                break
        else:
            return ({"status": "ok", "feedback": feedback}, tuple(images)), tuple(call_ids), tuple(image_call_ids)
        return (
            (
                {
                    "status": "warning",
                    "code": "user_guidance",
                    "stopped_at_step": last_step,
                    "message": "Received user guidance; unstarted actions in this batch were skipped",
                    "feedback": feedback,
                },
                tuple(images),
            ),
            tuple(call_ids),
            tuple(image_call_ids),
        )
