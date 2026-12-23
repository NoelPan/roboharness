"""Regression coverage for the full-screen terminal layout and task editor."""

from contextlib import redirect_stdout
import io
from threading import Event
from types import SimpleNamespace
import unittest

from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.mouse_events import MouseEventType
from prompt_toolkit.output import DummyOutput

from harness.banner import BANNER_VERSION, BANNER_WIDTH, format_plain_banner
from harness.events import EventLog, format_duration
from harness.terminal_ui import THEME, TaskChecklist, TerminalUI, Transcript


def serve_keys(ui, pipe, keys):
    ready = Event()

    def processed(processor):
        processor.after_key_press -= processed
        ui._app.loop.call_soon(ready.set)

    def send():
        ui._app.key_processor.after_key_press += processed
        pipe.send_text(keys)

    ui._app.loop.call_soon_threadsafe(send)
    if not ready.wait(timeout=2):
        raise AssertionError("Terminal UI did not process the input")


def render_screen(ui):
    ready = Event()

    def redraw():
        ui._app._redraw()
        ready.set()

    ui._app.loop.call_soon_threadsafe(redraw)
    if not ready.wait(timeout=2):
        raise AssertionError("Terminal UI did not redraw")
    return ui._app.renderer.last_rendered_screen


def _row_text(row):
    return "".join(text for _, text in row)


class TranscriptTests(unittest.TestCase):
    def test_pages_without_losing_position_when_new_messages_arrive(self):
        log = Transcript()
        log.append("model", "中英文档")
        log.append("local", "show")
        content = log.create_content(width=8, height=2)
        self.assertEqual(content.get_line(0), [("class:message.model.prefix", " • "), ("class:message.model", "中英")])
        self.assertEqual(content.get_line(1), [("", "   "), ("class:message.model", "文档")])
        self.assertEqual(content.get_line(2), [("class:message.local.prefix", " · "), ("class:message.local", "show")])
        self.assertEqual(log.top, 1)
        log.page(-1)
        log.append("tool", "move")
        log.create_content(width=8, height=2)
        self.assertEqual(log.top, 0)
        log.latest()
        log.create_content(width=8, height=2)
        self.assertEqual(log.top, 2)

    def test_message_prefixes_and_tool_parameter_style_survive_wrapping(self):
        log = Transcript()
        log.append("user", "看桌面")
        log.append("update", "Updated task")
        log.append("tool", "locate", parameters="camera:cam_head query:方块")
        log.append("warning", "WARN · move · id=req-1 · 夹爪目标开度超出")
        content = log.create_content(width=30, height=8)
        self.assertEqual(content.line_count, 6)
        self.assertEqual(content.get_line(0), [("class:message.user.prefix", " > "), ("class:message.user", "看桌面")])
        self.assertEqual(content.get_line(1), [("class:message.update.prefix", " • "), ("class:message.update", "Updated task")])
        self.assertEqual(content.get_line(2), [
            ("class:message.tool.prefix", " · "),
            ("class:message.tool", "locate  "),
            ("class:message.tool.key", "camera:"),
            ("class:message.tool.value", "cam_head "),
        ])
        self.assertEqual(content.get_line(3), [
            ("", "           "),
            ("class:message.tool.key", "query:"),
            ("class:message.tool.value", "方块"),
        ])
        self.assertEqual(content.get_line(4), [
            ("class:message.warning.badge", " • "),
            ("class:message.warning.badge", "WARN    "),
            ("class:message.warning", "move · id=req-1 · "),
        ])
        self.assertEqual(content.get_line(5), [
            ("", "           "),
            ("class:message.warning", "夹爪目标开度超出"),
        ])

    def test_waiting_status_follows_the_latest_output_and_clears(self):
        log = Transcript()
        log.append("tool", "locate")
        log.status = "⠋ thinking"
        content = log.create_content(width=40, height=8)
        self.assertEqual(content.get_line(1), [("class:status.spinner", " ⠋"), ("class:status.text", " thinking")])
        log.append("warning", "WARN · test")
        log.status = "⠙ thinking"
        content = log.create_content(width=40, height=8)
        self.assertEqual(content.get_line(2), [("class:status.spinner", " ⠙"), ("class:status.text", " thinking")])
        log.status = ""
        content = log.create_content(width=40, height=8)
        self.assertEqual(content.line_count, 2)

    def test_tool_call_displays_flat_ids_in_key_color(self):
        log = Transcript()
        events = EventLog(display=log)
        events.tool_call(1, 1, "locate", {"camera": "cam_head", "query": "方块"}, batch_id=3)
        events.tool_call(2, 0, "show", {})
        content = log.create_content(width=80, height=6)
        self.assertEqual(content.get_line(0), [
            ("class:message.tool.prefix", " · "),
            ("class:message.tool", "locate  "),
            ("class:message.tool.key", "b3-1"),
            ("", "  "),
            ("class:message.tool.key", "camera:"),
            ("class:message.tool.value", "cam_head "),
            ("class:message.tool.key", "query:"),
            ("class:message.tool.value", "方块"),
        ])
        self.assertEqual(content.get_line(1), [
            ("class:message.tool.prefix", " · "),
            ("class:message.tool", "show    "),
            ("class:message.tool.key", "s0"),
        ])

    def test_thinking_renders_in_unbold_grey_and_preserves_newlines(self):
        log = Transcript()
        events = EventLog(display=log)
        events.thinking("第一步 · completed 检查\n第二步移动")
        content = log.create_content(width=80, height=6)
        self.assertEqual(content.get_line(0), [
            ("class:message.thinking.prefix", " · "),
            ("class:message.thinking", "第一步 · completed 检查"),
        ])
        self.assertEqual(content.get_line(1), [
            ("", "   "),
            ("class:message.thinking", "第二步移动"),
        ])
        style_map = dict(THEME.style_rules)
        self.assertNotIn("bold", style_map["message.thinking"])
        self.assertNotIn("bold", style_map["message.thinking.prefix"])

    def test_debug_mode_renders_complete_tool_calls_and_receipts_in_tui_and_plain(self):
        log = Transcript()
        events = EventLog(display=log, debug=True)
        args = {"camera": "table_edge", "points": [{"xy": [0.42, 0.58], "label": "bowl_rim"}], "annotate": False}
        receipt = {
            "status": "ok",
            "camera": "table_edge",
            "points": [{"index": 0, "label": "bowl_rim", "xy": [0.42, 0.58], "status": "ok", "position_m": [0.1, 0.3, 0.8]}],
        }
        events.tool_call(7, 1, "measure", args, batch_id=2)
        events.tool_result(7, "measure", receipt, image_count=1)
        content = log.create_content(width=200, height=10)
        rendered = [_row_text(content.get_line(i)) for i in range(content.line_count)]
        self.assertTrue(any("[DEBUG] 调用 · measure · id=7 · batch=2 · step=1" in line and "bowl_rim" in line for line in rendered))
        self.assertTrue(any("[DEBUG] 回执 · measure · id=7 · images=1" in line and "[0.1,0.3,0.8]" in line for line in rendered))
        # Debug line uses message.debug prefix even if payload contains ' · completed'
        events.debug_line("[DEBUG] status · completed")
        content2 = log.create_content(width=200, height=10)
        self.assertEqual(content2.get_line(content2.line_count - 1)[0], ("class:message.debug.prefix", " · "))

        buf = io.StringIO()
        plain = EventLog(debug=True)
        with redirect_stdout(buf):
            plain.tool_call(7, 1, "measure", args, batch_id=2)
            plain.tool_result(7, "measure", receipt, image_count=1)
        out = buf.getvalue()
        self.assertIn("[DEBUG] 调用 · measure · id=7 · batch=2 · step=1", out)
        self.assertIn('"bowl_rim"', out)
        self.assertIn("[DEBUG] 回执 · measure · id=7 · images=1", out)
        self.assertIn("[0.1,0.3,0.8]", out)

    def test_finish_appends_duration_after_completed_and_failed_in_tui_and_plain_cli(self):
        self.assertEqual(format_duration(0), "0s")
        self.assertEqual(format_duration(0.4), "0s")
        self.assertEqual(format_duration(0.6), "1s")
        self.assertEqual(format_duration(59), "59s")
        self.assertEqual(format_duration(60), "1m0s")
        self.assertEqual(format_duration(194), "3m14s")
        self.assertEqual(format_duration(3665), "1h1m5s")

        # Full-screen TerminalUI transcript mode
        log = Transcript()
        events = EventLog(display=log)
        events.finish(
            {
                "task_id": "task-1",
                "status": "completed",
                "reason": "",
                "model": {"status": "completed"},
                "evaluation": {},
                "duration_s": 194,
            }
        )
        events.finish(
            {
                "task_id": "task-2",
                "status": "failed",
                "reason": "IK 无解",
                "model": {"status": "failed", "message": "IK 无解"},
                "evaluation": {},
                "duration_s": 82,
            }
        )
        content = log.create_content(width=80, height=6)
        self.assertEqual(content.get_line(0), [
            ("class:message.local.ok", " ✓ "),
            ("class:message.local", "task-1 · completed · 3m14s"),
        ])
        self.assertEqual(content.get_line(1), [
            ("class:message.model.prefix", " • "),
            ("class:message.model", "IK 无解"),
        ])
        self.assertEqual(content.get_line(2), [
            ("class:message.local.err", " ✗ "),
            ("class:message.local.err", "task-2 · failed · 1m22s"),
        ])

        # Plain CLI mode
        plain = EventLog()
        buf = io.StringIO()
        with redirect_stdout(buf):
            plain.finish(
                {
                    "task_id": "task-1",
                    "status": "completed",
                    "reason": "",
                    "tool_calls": 3,
                    "elapsed_s": 194.2,
                    "duration_s": 194,
                    "evaluation": {},
                }
            )
            plain.finish(
                {
                    "task_id": "task-2",
                    "status": "failed",
                    "reason": "IK 无解",
                    "tool_calls": 1,
                    "elapsed_s": 45.4,
                    "duration_s": 45,
                    "evaluation": {},
                }
            )
        lines = buf.getvalue().strip().splitlines()
        self.assertEqual(lines[0], "task-1 · completed · 3m14s · 工具 3 次")
        self.assertEqual(lines[1], "task-2 · failed · 45s · IK 无解 · 工具 1 次")

    def test_code_cell_and_result_render_in_tui_and_plain_cli_with_debug_preservation(self):
        style_map = dict(THEME.style_rules)
        for key in ("message.code.header", "message.code.gutter", "message.code", "message.code.comment"):
            self.assertIn(key, style_map)

        sample_code = (
            "# 定位方块并抓放\n"
            'cube = robo.locate("红色方块")["objects"][0]\n'
            'print("token=sk-secret-999")\n'
            'robo.move(arm="left", position_m=[0.15, 0.32, 0.89])\n'
        )
        sample_outcome = {
            "status": "ok",
            "feedback": [
                {"call_id": 1, "step": 0, "name": "locate", "status": "found", "objects": []},
                {"call_id": 2, "step": 0, "name": "locate", "status": "found", "objects": []},
                {"call_id": 3, "step": 1, "name": "show", "status": "ok", "camera": "cam_head"},
            ],
            "moved_arms": {
                "left": {
                    "moves": 6,
                    "grips": 2,
                    "tcp": {"position_m": [0.15, 0.32, 0.89], "euler_deg": [180.0, 0.0, -90.0]},
                    "opening_m": 0.08,
                    "contact": {"status": "bilateral_contact", "forces_n": {"left": 2.0, "right": 2.0}},
                },
                "right": {
                    "moves": 1,
                    "tcp": {"position_m": [0.2, 0.3, 0.9], "euler_deg": [180.0, 0.0, -90.0]},
                    "opening_m": 0.08,
                    "contact": "no_contact",
                },
            },
            "stdout": "done · completed with sk-secret-999",
        }

        # 1. TUI non-debug: renders python header, comment & code rows with │ rail, suppresses flat tool_call, renders summary
        log = Transcript()
        events = EventLog(secrets=("sk-secret-999",), display=log, debug=False)
        events.code_cell(2, sample_code)
        with events.in_code_cell():
            events.tool_call(1, 0, "locate", {"camera": "cam_head", "query": "红色方块"}, batch_id=2)
            events.locate_receipt(1, {"call_id": 1, "name": "locate", "status": "found", "objects": []})
            events.tool_result(1, "locate", {"status": "found", "objects": []})
            events.tool_call(2, 1, "move", {"arm": "left", "position_m": [0.15, 0.32, 0.89]}, batch_id=2)
        events.code_result(2, sample_outcome, call_count=10)

        # Zero flat "tool" rows were appended while inside in_code_cell()
        self.assertEqual([msg[0] for msg in log._messages], ["code", "code_result"])
        content = log.create_content(width=120, height=20)
        self.assertEqual(
            content.get_line(0),
            [
                ("class:message.tool.prefix", " · "),
                ("class:message.code.header", "python"),
                ("", "  "),
                ("class:message.tool.key", "b2"),
                ("", "  "),
                ("class:message.tool.key", "(4 lines)"),
            ],
        )
        self.assertEqual(
            content.get_line(1),
            [("class:message.code.gutter", " │ "), ("class:message.code.comment", "# 定位方块并抓放")],
        )
        self.assertEqual(
            content.get_line(2),
            [
                ("class:message.code.gutter", " │ "),
                ("class:message.code", 'cube = robo.locate("红色方块")["objects"][0]'),
            ],
        )
        self.assertEqual(
            content.get_line(3),
            [("class:message.code.gutter", " │ "), ("class:message.code", 'print("token=[REDACTED]")')],
        )
        # code_result uses ↳ prefix even when stdout contains " · completed"
        self.assertEqual(content.get_line(5)[0], ("class:message.local.prefix", " ↳ "))
        rendered_tui = "\n".join(_row_text(content.get_line(i)) for i in range(content.line_count))
        self.assertIn("locate×2 · show×1", rendered_tui)
        self.assertIn(
            "left: move×6 grip×2 · tcp (0.1500, 0.3200, 0.8900) m · open 80.0 mm · bilateral_contact",
            rendered_tui,
        )
        self.assertIn(
            "right: move×1 · tcp (0.2000, 0.3000, 0.9000) m · open 80.0 mm · no_contact",
            rendered_tui,
        )
        self.assertIn("stdout: done · completed with [REDACTED]", rendered_tui)
        self.assertNotIn("sk-secret-999", rendered_tui)

        # Narrow wrapping keeps │ gutter on continuation rows
        wrapped = log.create_content(width=24, height=30)
        wrapped_rows = [wrapped.get_line(i) for i in range(wrapped.line_count)]
        gutter_rows = [row for row in wrapped_rows if row and row[0] == ("class:message.code.gutter", " │ ")]
        self.assertGreater(len(gutter_rows), 4)

        # 2. Plain CLI non-debug: crisp code block + compact summary, suppresses flat tool_call & locate_receipt inside cell
        buf = io.StringIO()
        plain = EventLog(secrets=("sk-secret-999",), debug=False)
        with redirect_stdout(buf):
            plain.code_cell(2, sample_code)
            with plain.in_code_cell():
                plain.tool_call(1, 0, "locate", {"camera": "cam_head", "query": "红色方块"}, batch_id=2)
                plain.locate_receipt(1, {"call_id": 1, "name": "locate", "status": "found", "objects": []})
                plain.tool_call(2, 1, "move", {"arm": "left", "position_m": [0.15, 0.32, 0.89]}, batch_id=2)
            plain.code_result(2, sample_outcome, call_count=10)
            # Outside in_code_cell(), normal json-mode tool_call still renders identically
            plain.tool_call(3, 0, "show", {"camera": "cam_head"}, batch_id=3)
        plain_out = buf.getvalue()
        self.assertNotIn("\x1b[", plain_out)
        self.assertIn("run_python · batch=2 · 4 行", plain_out)
        self.assertIn("  │ # 定位方块并抓放", plain_out)
        self.assertIn('  │ print("token=[REDACTED]")', plain_out)
        self.assertNotIn("locate · id=1", plain_out)
        self.assertNotIn("locate 回执 · id=1", plain_out)
        self.assertNotIn("move · id=2", plain_out)
        self.assertIn("  ↳ locate×2 · show×1", plain_out)
        self.assertIn(
            "    left: move×6 grip×2 · tcp (0.1500, 0.3200, 0.8900) m · open 80.0 mm · bilateral_contact",
            plain_out,
        )
        self.assertIn("    stdout: done · completed with [REDACTED]", plain_out)
        self.assertNotIn("sk-secret-999", plain_out)
        self.assertIn("show · id=3 · batch=3 · step=0 · camera=cam_head", plain_out)

        # 3. Debug mode inside in_code_cell(): STILL emits [DEBUG] 调用 · and [DEBUG] 回执 · in both TUI & Plain CLI
        dbg_log = Transcript()
        dbg_tui = EventLog(display=dbg_log, debug=True)
        dbg_tui.code_cell(1, "robo.show()\n")
        with dbg_tui.in_code_cell():
            dbg_tui.tool_call(4, 0, "show", {"camera": "cam_head"}, batch_id=1)
            dbg_tui.tool_result(4, "show", {"status": "ok", "camera": "cam_head"}, image_count=1)
        self.assertNotIn("tool", [m[0] for m in dbg_log._messages])
        dbg_content = dbg_log.create_content(width=200, height=10)
        dbg_lines = [_row_text(dbg_content.get_line(i)) for i in range(dbg_content.line_count)]
        self.assertTrue(any("[DEBUG] 调用 · show · id=4 · batch=1 · step=0" in line for line in dbg_lines))
        self.assertTrue(any("[DEBUG] 回执 · show · id=4 · images=1" in line for line in dbg_lines))

        dbg_buf = io.StringIO()
        dbg_plain = EventLog(debug=True)
        with redirect_stdout(dbg_buf):
            dbg_plain.code_cell(1, "robo.show()\n")
            with dbg_plain.in_code_cell():
                dbg_plain.tool_call(4, 0, "show", {"camera": "cam_head"}, batch_id=1)
                dbg_plain.tool_result(4, "show", {"status": "ok", "camera": "cam_head"}, image_count=1)
        dbg_out = dbg_buf.getvalue()
        self.assertIn("run_python · batch=1 · 1 行", dbg_out)
        self.assertFalse(any(line.startswith("show · id=4") for line in dbg_out.splitlines()))
        self.assertIn("[DEBUG] 调用 · show · id=4 · batch=1 · step=0", dbg_out)
        self.assertIn("[DEBUG] 回执 · show · id=4 · images=1", dbg_out)

    def test_startup_banner_renders_block_art_and_narrow_fallback(self):
        log = Transcript()
        log.append("banner", "RoboHarness")

        wide = log.create_content(width=80, height=10)
        self.assertEqual(wide.line_count, 5)
        self.assertEqual(wide.get_line(1)[1][0], "class:banner.primary")
        self.assertEqual(wide.get_line(1)[2][0], "class:banner.accent")
        self.assertEqual(wide.get_line(3)[3], ("class:banner.version", f"  {BANNER_VERSION}"))
        self.assertIn("█▀▀▀▄", _row_text(wide.get_line(1)))
        self.assertIn("v0.1.0", _row_text(wide.get_line(3)))

        narrow = log.create_content(width=BANNER_WIDTH - 5, height=10)
        narrow_text = "\n".join(_row_text(narrow.get_line(i)) for i in range(narrow.line_count))
        self.assertIn("RoboHarness  v0.1.0", narrow_text)

        plain = format_plain_banner()
        self.assertNotIn("\x1b[", plain)
        self.assertEqual(len(plain.splitlines()), 3)
        self.assertIn("█▀▀▀▄", plain)
        self.assertTrue(plain.splitlines()[-1].endswith("  v0.1.0"))


class ChecklistTests(unittest.TestCase):
    def test_checklist_scrolls_under_a_fixed_heading(self):
        panel = TaskChecklist()
        items = (("已查看", True), ("核对", True), ("补拍", False), ("验收", False))
        panel.set_task("查看桌面", items)
        divider = [("class:plan.separator", "─" * 36)]
        content = panel.create_content(width=36, height=4)
        self.assertEqual(content.get_line(0), divider)
        self.assertEqual([_row_text(content.get_line(index)) for index in range(1, 4)],
                         [" • Current task  查看桌面  (2/4)", "   ✓ 核对", "   • 补拍"])
        panel.mouse_handler(SimpleNamespace(event_type=MouseEventType.SCROLL_DOWN))
        content = panel.create_content(width=36, height=4)
        self.assertEqual(content.get_line(0), divider)
        self.assertEqual([_row_text(content.get_line(index)) for index in range(1, 4)],
                         [" • Current task  查看桌面  (2/4)", "   • 补拍", "   · 验收"])
        panel.set_task("查看桌面", items[:-2] + (("补拍", True),))
        content = panel.create_content(width=36, height=4)
        self.assertEqual(_row_text(content.get_line(3)), "   ✓ 补拍")
        compact = panel.create_content(width=36, height=2)
        self.assertEqual(_row_text(compact.get_line(0)), " ✓ Current task  查看桌面  (3/3)")
        self.assertEqual(compact.get_line(0)[0], ("class:plan.done.mark", " ✓ "))
        self.assertEqual(_row_text(compact.get_line(1)), "   ✓ 补拍")
        panel.set_task("", ())
        self.assertEqual(panel.preferred_height(36, 10, False, None), 0)

    def test_checklist_without_plan_shows_only_current_task_and_supports_tri_state_items(self):
        panel = TaskChecklist()
        panel.set_task("打开夹爪", ())
        self.assertEqual(panel.preferred_height(36, 10, False, None), 2)
        content = panel.create_content(width=36, height=2)
        self.assertEqual(content.line_count, 2)
        self.assertEqual(content.get_line(0), [("class:plan.separator", "─" * 36)])
        self.assertEqual(_row_text(content.get_line(1)), " • Current task  打开夹爪")

        panel.set_task("打开夹爪", (), completed=True)
        done_content = panel.create_content(width=36, height=2)
        self.assertEqual(_row_text(done_content.get_line(1)), " ✓ Current task  打开夹爪")
        self.assertEqual(done_content.get_line(1)[0], ("class:plan.done.mark", " ✓ "))

        panel.set_task(
            "搬运方块",
            (("定位方块", "completed"), ("抓取方块", "in_progress"), ("放入盒子", "pending")),
        )
        content = panel.create_content(width=36, height=5)
        self.assertEqual(
            [_row_text(content.get_line(i)) for i in range(1, 5)],
            [" • Current task  搬运方块  (1/3)", "   ✓ 定位方块", "   • 抓取方块", "   · 放入盒子"],
        )

        panel.set_task(
            "搬运方块",
            (("定位方块", "completed"), ("抓取方块", "completed"), ("放入盒子", "completed")),
        )
        all_done = panel.create_content(width=36, height=5)
        self.assertEqual(_row_text(all_done.get_line(1)), " ✓ Current task  搬运方块  (3/3)")
        self.assertEqual(all_done.get_line(1)[0], ("class:plan.done.mark", " ✓ "))


class EditorTests(unittest.TestCase):
    def test_running_input_is_guidance_for_the_current_task_only(self):
        with create_pipe_input() as pipe:
            with TerminalUI(input=pipe, output=DummyOutput()) as ui:
                ui.set_running(True)
                serve_keys(ui, pipe, "改用右臂\r先观察\r")
                self.assertIsNone(ui.poll())
                self.assertEqual(ui.take_guidance(), ("改用右臂", "先观察"))
                self.assertEqual(ui._app.current_buffer.text, "")
                self.assertEqual(list(ui._transcript._messages), [("local", "引导已排队", "", "")] * 2)
                serve_keys(ui, pipe, "迟到的引导\r")
                self.assertEqual(ui.set_running(False), ("迟到的引导",))
                self.assertEqual(ui.take_guidance(), ())
                ui.set_waiting(True)
                serve_keys(ui, pipe, "新任务\r")
                self.assertEqual(ui.poll(), "新任务")

    def test_draft_and_scrolling_do_not_submit_until_ready(self):
        with create_pipe_input() as pipe:
            with TerminalUI(input=pipe, output=DummyOutput()) as ui:
                serve_keys(ui, pipe, "\x1b[200~查看\n桌面\x1b[201~\r\x1b[5~")
                screen = render_screen(ui)
                cursor = screen.get_cursor_position(ui._app.layout.current_window)
                self.assertEqual(screen.data_buffer[cursor.y - 1][0].char, "─")
                self.assertEqual(screen.data_buffer[cursor.y][1].char, "查")
                self.assertEqual(screen.data_buffer[cursor.y + 1][0].char, "─")
                self.assertIsNone(ui.poll())
                ui.set_waiting(True)
                serve_keys(ui, pipe, "\r")
                self.assertEqual(ui.poll(), "查看 桌面")
                ui.set_waiting(True)
                serve_keys(ui, pipe, "\x04")
                self.assertEqual(ui.poll(), "exit")
                serve_keys(ui, pipe, "\x03")
                self.assertTrue(ui.stop_requested.is_set())

    def test_status_bar_shows_model_context_and_live_tokens_without_scene_or_robot(self):
        with create_pipe_input() as pipe:
            with TerminalUI(input=pipe, output=DummyOutput()) as ui:
                ui.set_metadata(model="gpt-6.2-astra", effort="high", context_tokens=0, tokens=0)
                screen = render_screen(ui)
                cursor = screen.get_cursor_position(ui._app.layout.current_window)
                bottom_row = "".join(screen.data_buffer[cursor.y + 2][x].char for x in range(80)).strip()
                self.assertIn("model: gpt-6.2-astra (high)", bottom_row)
                self.assertIn("context: 0", bottom_row)
                self.assertIn("token: 0", bottom_row)
                self.assertNotIn("scene:", bottom_row)
                self.assertNotIn("robot:", bottom_row)

                events = EventLog(display=ui)
                events.record_usage({"input_tokens": 850, "output_tokens": 100, "total_tokens": 950})
                screen = render_screen(ui)
                bottom_row = "".join(screen.data_buffer[cursor.y + 2][x].char for x in range(80)).strip()
                self.assertIn("context: 850", bottom_row)
                self.assertIn("token: 950", bottom_row)

                ui.set_tokens(101778, context_tokens=12450)
                screen = render_screen(ui)
                bottom_row = "".join(screen.data_buffer[cursor.y + 2][x].char for x in range(80)).strip()
                self.assertIn("context: 12.4k", bottom_row)
                self.assertIn("token: 101.8k", bottom_row)

                events.begin("task-2", "新任务")
                screen = render_screen(ui)
                cursor = screen.get_cursor_position(ui._app.layout.current_window)
                bottom_row = "".join(screen.data_buffer[cursor.y + 2][x].char for x in range(80)).strip()
                self.assertIn("context: 0", bottom_row)
                self.assertIn("token: 101.8k", bottom_row)
                task_row = "".join(screen.data_buffer[cursor.y - 2][x].char for x in range(80)).strip()
                self.assertEqual(task_row, "• Current task  新任务")

                events.finish({"task_id": "task-2", "status": "completed", "reason": "", "model": {"status": "completed"}, "evaluation": {}})
                screen = render_screen(ui)
                cursor = screen.get_cursor_position(ui._app.layout.current_window)
                task_row = "".join(screen.data_buffer[cursor.y - 2][x].char for x in range(80)).strip()
                self.assertEqual(task_row, "✓ Current task  新任务")
