"""Full-screen transcript and task editor for interactive terminals."""

from asyncio import sleep
from collections import deque
from functools import lru_cache
from itertools import cycle
import os
from queue import Empty, SimpleQueue
import re
from threading import Event, Lock, Thread

from prompt_toolkit.application import Application
from prompt_toolkit.data_structures import Point
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import Dimension, HSplit, Layout, ScrollOffsets, VSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl, UIContent, UIControl
from prompt_toolkit.mouse_events import MouseEventType
from prompt_toolkit.output import ColorDepth
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import TextArea

from .banner import BANNER_ROWS, BANNER_TITLE, BANNER_VERSION, BANNER_WIDTH
from .protocol import EXIT_COMMANDS


TRANSCRIPT_LIMIT = 500
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
WHEEL_ROWS = {MouseEventType.SCROLL_UP: -3, MouseEventType.SCROLL_DOWN: 3}
MESSAGE_PREFIXES = {"user": " > ", "model": " • ", "update": " • "}
_PARAM_KEY = re.compile(r"(?<!\S)([a-z_]+:)")
THEME = Style.from_dict({
    "": "#e6edf3",
    "metadata": "#7d8590",
    "metadata.label": "#6e7681",
    "metadata.value": "#c9d1d9",
    "metadata.dim": "#7d8590",
    "metadata.sep": "#484f58",
    "metadata.token": "#79c0ff",
    "message.user": "#f0f6fc bold",
    "message.user.prefix": "#7aa2f7 bold",
    "message.model": "#e6edf3",
    "message.model.prefix": "#3fb950",
    "message.update": "#c9d1d9 bold",
    "message.update.prefix": "#a371f7",
    "message.tool": "#79c0ff bold",
    "message.tool.prefix": "#484f58",
    "message.tool.key": "#6e7681",
    "message.tool.value": "#adbac7",
    "message.code.header": "#79c0ff bold",
    "message.code.gutter": "#484f58",
    "message.code": "#e6edf3",
    "message.code.comment": "#8b949e italic",
    "message.warning": "#d29922",
    "message.warning.badge": "#e3b341 bold",
    "message.local": "#8b949e",
    "message.local.prefix": "#6e7681",
    "message.local.ok": "#3fb950",
    "message.local.err": "#f85149",
    "message.thinking": "#7d8590",
    "message.thinking.prefix": "#6e7681",
    "message.debug": "#8b949e",
    "message.debug.prefix": "#58a6ff",
    "status.spinner": "#7aa2f7 bold",
    "status.text": "#8b949e italic",
    "plan.separator": "#30363d",
    "plan.icon": "#7aa2f7",
    "plan.label": "#8b949e",
    "plan.title": "#f0f6fc bold",
    "plan.progress": "#7d8590",
    "plan.progress.done": "#3fb950",
    "plan.done.mark": "#3fb950",
    "plan.done.text": "#7d8590",
    "plan.active.mark": "#7aa2f7 bold",
    "plan.active.text": "#f0f6fc",
    "plan.pending.mark": "#484f58",
    "plan.pending.text": "#adbac7",
    "input.border": "#4b5568",
    "input.area": "#f0f6fc",
    "selected": "noreverse underline",
    "window-too-small": "#e6edf3 bg:default",
    "banner.primary": "#f0f6fc bold",
    "banner.accent": "#7aa2f7 bold",
    "banner.version": "#7d8590",
})


def _fragments_width(fragments):
    return sum(get_cwidth(ch) for _, text in fragments for ch in text)


def _wrap_fragments(fragments, width, *, prefix=(), continuation=()):
    width = max(1, width)
    prefix_w = _fragments_width(prefix)
    cont_w = _fragments_width(continuation)
    use_prefix = prefix if prefix_w < width else ()
    use_cont = continuation if cont_w < width else ()
    first_indent = _fragments_width(use_prefix)
    next_indent = _fragments_width(use_cont)
    rows = []
    row = list(use_prefix)
    cells = first_indent

    def flush():
        nonlocal row, cells
        rows.append(row)
        row = list(use_cont)
        cells = next_indent

    for style, text in fragments:
        if style == "class:message.tool.key":
            min_cells = first_indent if not rows else next_indent
            if cells > max(min_cells, next_indent) and cells + _fragments_width([(style, text)]) > width:
                flush()
        for line_idx, line in enumerate(text.split("\n")):
            if line_idx > 0:
                flush()
            buf = []
            for ch in line:
                size = get_cwidth(ch)
                min_cells = first_indent if not rows else next_indent
                if size and cells + size > width and cells > min_cells:
                    if buf:
                        row.append((style, "".join(buf)))
                        buf = []
                    flush()
                buf.append(ch)
                cells += size
            if buf:
                row.append((style, "".join(buf)))
    rows.append(row)
    return rows


def _tool_param_fragments(parameters):
    parts = _PARAM_KEY.split(parameters)
    fragments = []
    for index, part in enumerate(parts):
        if not part:
            continue
        style = "class:message.tool.key" if index % 2 == 1 else "class:message.tool.value"
        fragments.append((style, part))
    return fragments


def _status_line(status):
    if status and status[0] in SPINNER:
        return [("class:status.spinner", f" {status[0]}"), ("class:status.text", status[1:])]
    return [("class:status.text", f" {status}")]


def _format_tokens(count):
    if count < 1000:
        return str(count)
    return f"{count / 1000:.1f}k"


@lru_cache(maxsize=2 * TRANSCRIPT_LIMIT)
def _message_rows(kind, text, parameters, meta, width):
    continuation = [("", "   ")]
    if kind == "banner":
        if width >= BANNER_WIDTH + 2:
            indent = "  "
            rows = [[]]
            for idx, (left, right) in enumerate(BANNER_ROWS):
                row = [
                    ("", indent),
                    ("class:banner.primary", left),
                    ("class:banner.accent", right),
                ]
                if idx == len(BANNER_ROWS) - 1:
                    row.append(("class:banner.version", f"  {BANNER_VERSION}"))
                rows.append(row)
            rows.append([])
            return rows
        rows = [[]]
        rows.extend(_wrap_fragments(
            [
                ("class:banner.primary", "Robo"),
                ("class:banner.accent", "Harness"),
                ("class:banner.version", f"  {BANNER_VERSION}"),
            ],
            width,
            prefix=[("", "  ")],
            continuation=[("", "  ")],
        ))
        rows.append([])
        return rows
    if kind == "tool":
        prefix = [("class:message.tool.prefix", " · ")]
        if not parameters and not meta:
            return _wrap_fragments([("class:message.tool", text)], width, prefix=prefix, continuation=continuation)
        label = f"{text:<6}  " if width >= 20 else f"{text}  "
        fragments = [("class:message.tool", label)]
        if meta:
            fragments.append(("class:message.tool.key", meta))
            if parameters:
                fragments.append(("", "  "))
        if parameters:
            fragments.extend(_tool_param_fragments(parameters))
        cont = [("", " " * (3 + len(label)))] if width >= 28 else continuation
        return _wrap_fragments(fragments, width, prefix=prefix, continuation=cont)

    if kind == "code":
        prefix = [("class:message.tool.prefix", " · ")]
        header_fragments = [("class:message.code.header", "python")]
        if meta:
            header_fragments.extend([("", "  "), ("class:message.tool.key", meta)])
        if parameters:
            header_fragments.extend([("", "  "), ("class:message.tool.key", f"({parameters})")])
        rows = _wrap_fragments(header_fragments, width, prefix=prefix, continuation=continuation)
        rail = [("class:message.code.gutter", " │ ")]
        for source_line in text.split("\n"):
            style = "class:message.code.comment" if source_line.lstrip().startswith("#") else "class:message.code"
            rows.extend(_wrap_fragments([(style, source_line)], width, prefix=rail, continuation=rail))
        return rows

    if kind == "code_result":
        prefix = [("class:message.local.prefix", " ↳ ")]
        return _wrap_fragments([("class:message.local", text)], width, prefix=prefix, continuation=continuation)

    if kind == "warning":
        prefix = [("class:message.warning.badge", " • ")]
        if text.startswith("WARN · "):
            label = f"{'WARN':<6}  " if width >= 20 else "WARN  "
            fragments = [("class:message.warning.badge", label), ("class:message.warning", text[7:])]
            cont = [("", " " * (3 + len(label)))] if width >= 28 else continuation
            return _wrap_fragments(fragments, width, prefix=prefix, continuation=cont)
        return _wrap_fragments([("class:message.warning", text)], width, prefix=prefix, continuation=continuation)

    if kind == "thinking":
        prefix = [("class:message.thinking.prefix", " · ")]
        return _wrap_fragments([("class:message.thinking", text)], width, prefix=prefix, continuation=continuation)

    if kind == "debug":
        prefix = [("class:message.debug.prefix", " · ")]
        return _wrap_fragments([("class:message.debug", text)], width, prefix=prefix, continuation=continuation)

    if kind in MESSAGE_PREFIXES:
        prefix = [(f"class:message.{kind}.prefix", MESSAGE_PREFIXES[kind])]
        return _wrap_fragments([(f"class:message.{kind}", text)], width, prefix=prefix, continuation=continuation)

    if " · completed" in text:
        prefix = [("class:message.local.ok", " ✓ ")]
        style = "class:message.local"
    elif any(tag in text for tag in (" · failed", " · timeout", " · stopped")):
        prefix = [("class:message.local.err", " ✗ ")]
        style = "class:message.local.err"
    else:
        prefix = [("class:message.local.prefix", " · ")]
        style = f"class:message.{kind}"
    return _wrap_fragments([(style, text)], width, prefix=prefix, continuation=continuation)


class Transcript(UIControl):
    """Scroll by display rows while keeping keyboard focus in the task editor."""

    def __init__(self):
        self.status = ""
        self._messages = deque(maxlen=TRANSCRIPT_LIMIT)
        self._rows = []
        self._width = 0
        self._height = 1
        self.top = self._bottom = 0
        self._follow = True
        self._dirty = True

    def append(self, kind, text, parameters="", meta=""):
        if len(self._messages) == self._messages.maxlen and not self._follow:
            evicted = len(_message_rows(*self._messages[0], self._width))
            if len(self._messages) > 1 and self._messages[1][0] == "user":
                evicted += 1
            self.top = max(0, self.top - evicted)
        self._messages.append((kind, text, parameters, meta))
        self._dirty = True

    def create_content(self, width, height):
        if self._dirty or width != self._width:
            self._width = width
            rows = []
            for index, message in enumerate(self._messages):
                if index > 0 and message[0] == "user":
                    rows.append([])
                rows.extend(_message_rows(*message, width))
            self._rows = rows
            self._dirty = False
        rows = self._rows
        status = self.status
        row_count = len(rows) + int(bool(status))

        def line(index):
            if index == len(rows):
                return _status_line(status)
            return rows[index]

        self._height = max(1, height)
        self._bottom = max(0, row_count - self._height)
        self.top = self._bottom if self._follow else min(self.top, self._bottom)
        # The hidden cursor is the viewport anchor used by Window's scroll logic.
        return UIContent(get_line=line, line_count=row_count,
                         cursor_position=Point(x=0, y=self.top), show_cursor=False)

    def scroll(self, rows):
        self.top = min(max(0, self.top + rows), self._bottom)
        self._follow = self.top == self._bottom

    def page(self, direction):
        self.scroll(direction * max(1, self._height - 1))

    def latest(self):
        self._follow = True

    def mouse_handler(self, event):
        if rows := WHEEL_ROWS.get(event.event_type):
            self.scroll(rows)
            return None
        return NotImplemented


@lru_cache(maxsize=8)
def _checklist_rows(task, items, width, completed=False):
    normalized = []
    first_uncompleted = True
    for goal, state in items:
        if isinstance(state, bool):
            if state:
                status = "completed"
            elif first_uncompleted:
                status = "in_progress"
                first_uncompleted = False
            else:
                status = "pending"
        else:
            status = state
        normalized.append((goal, status))

    done_count = sum(1 for _, status in normalized if status == "completed")
    total_count = len(normalized)
    heading_done = (done_count == total_count) if total_count else completed
    progress_style = "class:plan.progress.done" if total_count and done_count == total_count else "class:plan.progress"
    heading_fragments = [
        ("class:plan.label", "Current task  "),
        ("class:plan.title", task),
    ]
    if total_count:
        heading_fragments.append((progress_style, f"  ({done_count}/{total_count})"))
    heading_prefix = [("class:plan.done.mark", " ✓ ")] if heading_done else [("class:plan.icon", " • ")]
    heading = _wrap_fragments(
        heading_fragments,
        width,
        prefix=heading_prefix,
        continuation=[("", "   ")],
    )
    indent = "   " if width >= 12 else " "
    rows = []
    next_item = 0
    for goal, status in normalized:
        if status == "completed":
            mark_style, mark, text_style = "class:plan.done.mark", "✓ ", "class:plan.done.text"
        elif status == "in_progress":
            mark_style, mark, text_style = "class:plan.active.mark", "• ", "class:plan.active.text"
        else:
            mark_style, mark, text_style = "class:plan.pending.mark", "· ", "class:plan.pending.text"
        prefix = [("", indent), (mark_style, mark)]
        cont = [("", " " * (len(indent) + 2))]
        rows.extend(_wrap_fragments([(text_style, goal)], width, prefix=prefix, continuation=cont))
        if status == "completed":
            next_item = len(rows)
    return heading, rows, next_item


class TaskChecklist(UIControl):
    """Keep the task heading in view when the checklist exceeds its space."""

    def __init__(self):
        self._task, self._items, self._completed = "", (), False
        self._scroll = None
        self._top = self._bottom = 0

    def set_task(self, task, items, *, completed=False):
        if (task, items, completed) == (self._task, self._items, self._completed):
            return
        self._task, self._items, self._completed = task, items, completed
        self._scroll = None

    def preferred_height(self, width, max_available_height, wrap_lines, get_line_prefix):
        if not self._task:
            return 0
        heading, rows, _ = _checklist_rows(self._task, self._items, width, self._completed)
        return 1 + len(heading) + len(rows)

    def create_content(self, width, height):
        if not self._task:
            return UIContent(show_cursor=False)
        heading, rows, next_item = _checklist_rows(self._task, self._items, width, self._completed)
        if not rows:
            show_separator = height >= 2
            height -= int(show_separator)
            lines = list(heading[:max(1, height)])
            if show_separator:
                lines.insert(0, [("class:plan.separator", "─" * width)])
            self._top = self._bottom = 0
            return UIContent(get_line=lines.__getitem__, line_count=len(lines), show_cursor=False)
        show_separator = height >= 3
        height -= int(show_separator)
        heading = heading[:max(1, height - 1)]
        visible = height - len(heading)
        self._bottom = max(0, len(rows) - visible)
        top = max(0, next_item - 1) if self._scroll is None else self._scroll
        self._top = min(top, self._bottom)
        lines = list(heading) + list(rows[self._top:self._top + visible])
        if show_separator:
            lines.insert(0, [("class:plan.separator", "─" * width)])
        return UIContent(get_line=lines.__getitem__, line_count=len(lines), show_cursor=False)

    def mouse_handler(self, event):
        if rows := WHEEL_ROWS.get(event.event_type):
            self._scroll = min(self._bottom, max(0, self._top + rows))
            return None
        return NotImplemented


class TerminalUI:
    """Own terminal rendering on a UI thread and collect submitted input."""

    def __init__(self, *, input=None, output=None):
        self.stop_requested = Event()
        self._started = Event()
        self._failure = None
        self._tasks = SimpleQueue()
        self._waiting = False
        self._guidance_lock = Lock()
        self._running = False
        self._guidance = deque()
        self._metadata = ""
        self._model = None
        self._effort = None
        self._context_tokens = 0
        self._tokens = 0
        self._animation = None
        self._transcript = Transcript()
        self._checklist = TaskChecklist()
        editor = TextArea(multiline=False, wrap_lines=False, style="class:input.area")
        input_box = HSplit([
            Window(height=1, char="─", style="class:input.border"),
            VSplit([
                Window(width=1),
                editor,
                Window(width=1),
            ], height=1),
            Window(height=1, char="─", style="class:input.border"),
        ])
        layout = Layout(HSplit([
            Window(self._transcript, height=Dimension(min=1),
                   get_vertical_scroll=lambda _: self._transcript.top,
                   scroll_offsets=ScrollOffsets()),
            Window(self._checklist, height=self._checklist_height, dont_extend_height=True),
            input_box,
            Window(FormattedTextControl(self._metadata_tokens), height=Dimension(min=1, max=3),
                   dont_extend_height=True, wrap_lines=True, style="class:metadata"),
        ]), focused_element=editor)
        color_depth = ColorDepth.from_env()
        if color_depth is None and os.getenv("COLORTERM") in ("truecolor", "24bit"):
            color_depth = ColorDepth.TRUE_COLOR
        self._app = Application(layout=layout, key_bindings=self._bindings(), style=THEME, color_depth=color_depth,
                                input=input, output=output,
                                full_screen=True, mouse_support=True, min_redraw_interval=0.02)
        self._thread = Thread(target=self._run, name="terminal-ui")

    def __enter__(self):
        self._thread.start()
        try:
            self._started.wait()
            if self._failure is not None:
                raise self._failure
        except BaseException:
            self._close()
            raise
        return self

    def __exit__(self, exc_type, _exc, _traceback):
        self._close()
        if exc_type is None and self._failure is not None:
            raise self._failure

    def append(self, kind, text, *, parameters="", meta=""):
        self._update(self._transcript.append, kind, text, parameters, meta)

    def show_banner(self):
        self.append("banner", BANNER_TITLE)

    def set_metadata(self, metadata="", *, model=None, effort=None, context_tokens=None, tokens=None):
        self._update(self._set_metadata, metadata, model, effort, context_tokens, tokens)

    def set_tokens(self, tokens, *, context_tokens=None):
        self._update(self._set_tokens, tokens, context_tokens)

    def set_context_tokens(self, context_tokens):
        self._update(setattr, self, "_context_tokens", context_tokens)

    def set_task(self, task, items, *, completed=False):
        self._update(lambda: self._checklist.set_task(task, items, completed=completed))

    def set_status(self, label):
        self._update(self._set_status, label)

    def set_waiting(self, waiting):
        self._update(setattr, self, "_waiting", waiting)

    def set_running(self, running):
        with self._guidance_lock:
            self._running = running
            if not running:
                remaining = tuple(self._guidance)
                self._guidance.clear()
                return remaining

    def take_guidance(self):
        with self._guidance_lock:
            guidance = tuple(self._guidance)
            self._guidance.clear()
            return guidance

    def poll(self):
        try:
            return self._tasks.get_nowait()
        except Empty:
            return None

    def _set_metadata(self, metadata, model, effort, context_tokens, tokens):
        self._metadata = metadata
        if model is not None:
            self._model = model
        if effort is not None:
            self._effort = effort
        if context_tokens is not None:
            self._context_tokens = context_tokens
        if tokens is not None:
            self._tokens = tokens

    def _set_tokens(self, tokens, context_tokens):
        self._tokens = tokens
        if context_tokens is not None:
            self._context_tokens = context_tokens

    def _metadata_tokens(self):
        if self._model is None:
            return [("class:metadata", f" {self._metadata}")] if self._metadata else []
        tokens = [
            ("class:metadata.label", " model: "),
            ("class:metadata.value", self._model),
        ]
        if self._effort:
            tokens.append(("class:metadata.dim", f" ({self._effort})"))
        tokens.extend([
            ("class:metadata.sep", "  ·  "),
            ("class:metadata.label", "context: "),
            ("class:metadata.value", _format_tokens(self._context_tokens)),
            ("class:metadata.sep", "  ·  "),
            ("class:metadata.label", "token: "),
            ("class:metadata.token", _format_tokens(self._tokens)),
        ])
        return tokens

    def _update(self, callback, *args):
        def update():
            callback(*args)
            self._app.invalidate()

        self._schedule(update)

    def _set_status(self, label):
        if self._animation is not None:
            self._animation.cancel()
            self._animation = None
        self._transcript.status = label
        if label == "thinking":
            frames = cycle(SPINNER)
            self._transcript.status = f"{next(frames)} thinking…"
            self._animation = self._app.create_background_task(self._animate_thinking(frames))

    async def _animate_thinking(self, frames):
        for frame in frames:
            await sleep(0.10)
            self._transcript.status = f"{frame} thinking…"
            self._app.invalidate()

    def _checklist_height(self):
        rows = self._app.output.get_size().rows
        # Reserve room for the metadata, transcript, and framed editor.
        return Dimension(max=max(0, min(rows // 2, rows - 7)))

    def _submit(self, buffer):
        task = buffer.text.strip()
        if not task or self.stop_requested.is_set():
            return
        with self._guidance_lock:
            if self._running:
                if task.lower() in EXIT_COMMANDS:
                    return
                self._guidance.append(task)
                self._transcript.append("local", "引导已排队")
            elif self._waiting:
                self._waiting = False
                self._tasks.put(task)
            else:
                return
        self._transcript.latest()
        buffer.append_to_history()
        buffer.reset()

    def _bindings(self):
        keys = KeyBindings()

        @keys.add("enter")
        def submit(event):
            self._submit(event.current_buffer)

        @keys.add("pageup")
        def older(_event):
            self._transcript.page(-1)

        @keys.add("pagedown")
        def newer(_event):
            self._transcript.page(1)

        @keys.add("c-end")
        def latest(_event):
            self._transcript.latest()

        @keys.add("c-c", eager=True)
        def interrupt(_event):
            self.stop_requested.set()

        @keys.add("c-d", filter=Condition(lambda: self._waiting and not self._app.current_buffer.text))
        def eof(_event):
            self._waiting = False
            self._tasks.put("exit")

        @keys.add(Keys.BracketedPaste)
        def paste(event):
            event.current_buffer.insert_text(" ".join(event.data.splitlines()))

        return keys

    def _run(self):
        try:
            self._app.run(pre_run=self._started.set, handle_sigint=False, set_exception_handler=False)
        except EOFError:
            pass
        except Exception as exc:
            self._failure = exc
        finally:
            self.stop_requested.set()
            self._started.set()

    def _schedule(self, callback, *args):
        # EOF can close the renderer's loop while the control thread posts a message.
        loop = self._app.loop
        if loop is not None:
            try:
                loop.call_soon_threadsafe(callback, *args)
            except RuntimeError:
                if not loop.is_closed():
                    raise

    def _close(self):
        self._started.wait()
        self._schedule(self._exit_application)
        self._thread.join()

    def _exit_application(self):
        future = self._app.future
        if future is not None and not future.done():
            self._app.exit()
