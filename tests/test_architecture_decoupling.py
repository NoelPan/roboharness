"""Static import boundary checks, unified root config + independent sim config validation, and plugin loading."""

import ast
import json
from pathlib import Path
import tempfile
import unittest

from bridge.base import RobotBridge
from bridge.factory import create_bridge
from bridge.protocol import ToolResult
from harness.config import ROOT, load_config, validate_bridge_config
from sim.config import load_sim_config


def _imported_roots(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


class DummyPluginBridge(RobotBridge):
    """Minimal plugin class for verifying dynamic `module:Class` bridge loading."""

    def __init__(self, bridge_config, **_kwargs):
        self.bridge_config = bridge_config

    def show(self, camera=None, *, call_id=None, batch_id=None, step=None, task_id=None):
        return ToolResult({"status": "ok", "camera": camera or "cam0"}, images=(b"\xff\xd8\xff\xd9",))

    def locate(self, query, camera=None, *, call_id=None, batch_id=None, step=None, task_id=None):
        return ToolResult({"status": "not_found", "objects": [], "unresolved": [query]})

    def move(self, arguments, *, call_id=None, batch_id=None, step=None, task_id=None):
        return ToolResult({"status": "ok", "reached": True})

    def grip(self, arguments, *, call_id=None, batch_id=None, step=None, task_id=None):
        return ToolResult({"status": "ok", "measured_opening_m": arguments["opening_m"]})


class ArchitectureDecouplingTests(unittest.TestCase):
    def test_harness_has_zero_sim_or_mujoco_imports(self):
        harness_dir = ROOT / "harness"
        for py_file in sorted(harness_dir.glob("*.py")):
            with self.subTest(file=py_file.name):
                roots = _imported_roots(py_file)
                self.assertNotIn("sim", roots, f"{py_file} must not import sim")
                self.assertNotIn("mujoco", roots, f"{py_file} must not import mujoco")

    def test_bridge_core_and_http_have_zero_sim_or_mujoco_imports(self):
        for rel in ("bridge/protocol.py", "bridge/base.py", "bridge/http_client.py", "bridge/http_server.py"):
            path = ROOT / rel
            with self.subTest(file=rel):
                roots = _imported_roots(path)
                self.assertNotIn("sim", roots)
                self.assertNotIn("mujoco", roots)

    def test_root_config_rejects_backend_internals_and_supports_bridge_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"

            # Reject backend sections leaked into root config.json
            cfg.write_text(json.dumps({"provider": {"model": "m"}, "control": {"max_payload_kg": 2.0}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sim/config.json"):
                load_config(cfg)

            # Reject MuJoCo scene/control leaked into bridge section
            cfg.write_text(
                json.dumps({"provider": {"model": "m"}, "bridge": {"type": "mujoco", "scene": "pen"}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "sim/config.json"):
                load_config(cfg)

            # Valid default MuJoCo bridge
            cfg.write_text(
                json.dumps({"provider": {"model": "m", "api_key": "sk-test"}, "runtime": {"max_decisions": 16}}),
                encoding="utf-8",
            )
            loaded = load_config(cfg)
            self.assertEqual(loaded["bridge"]["type"], "mujoco")
            self.assertEqual(loaded["runtime"]["max_decisions"], 16)
            self.assertEqual(loaded["runtime"]["action_mode"], "tool_calling")
            self.assertEqual(
                loaded["tools"],
                {"get_info": True, "measure": True, "wait": True, "update_plan": False, "edit_skill": False},
            )

            # Reject removed/unknown action modes
            for bad_mode in ("code", "code_tools", "xml"):
                cfg.write_text(
                    json.dumps({"provider": {"model": "m"}, "runtime": {"action_mode": bad_mode}}),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "action_mode"):
                    load_config(cfg)

            # Valid partial tools override
            cfg.write_text(
                json.dumps(
                    {
                        "provider": {"model": "m"},
                        "tools": {
                            "get_info": False,
                            "measure": False,
                            "wait": False,
                            "update_plan": True,
                            "edit_skill": True,
                        },
                    }
                ),
                encoding="utf-8",
            )
            tools_loaded = load_config(cfg)
            self.assertEqual(
                tools_loaded["tools"],
                {"get_info": False, "measure": False, "wait": False, "update_plan": True, "edit_skill": True},
            )

            # Reject core mandatory tool name or unknown tool name in tools section
            cfg.write_text(json.dumps({"provider": {"model": "m"}, "tools": {"locate": False}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tools.locate"):
                load_config(cfg)

            cfg.write_text(json.dumps({"provider": {"model": "m"}, "tools": {"teleport": True}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tools.teleport"):
                load_config(cfg)

            # Reject non-boolean tool switch
            cfg.write_text(json.dumps({"provider": {"model": "m"}, "tools": {"update_plan": "no"}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tools.update_plan"):
                load_config(cfg)

            # Valid HTTP bridge config
            cfg.write_text(
                json.dumps(
                    {
                        "provider": {"model": "m"},
                        "bridge": {"type": "http", "base_url": "http://127.0.0.1:9999", "request_timeout_s": 15.0},
                    }
                ),
                encoding="utf-8",
            )
            http_loaded = load_config(cfg)
            self.assertEqual(http_loaded["bridge"]["type"], "http")
            self.assertEqual(http_loaded["bridge"]["base_url"], "http://127.0.0.1:9999")
            self.assertEqual(http_loaded["bridge"]["request_timeout_s"], 15.0)

            # Custom Python plugin bridge loading
            plugin_bridge = validate_bridge_config(
                {"type": "tests.test_architecture_decoupling:DummyPluginBridge", "custom_flag": 42}
            )
            bridge = create_bridge(plugin_bridge)
            self.assertIsInstance(bridge, DummyPluginBridge)
            self.assertEqual(bridge.bridge_config["custom_flag"], 42)

    def test_sim_config_is_independently_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sim_config.json"
            path.write_text(
                json.dumps({"scene": "pen", "robot": "piper", "perception": {"locate_noise_m": 0.002}}),
                encoding="utf-8",
            )
            loaded = load_sim_config(path)
            self.assertEqual(loaded["scene"], "pen")
            self.assertEqual(loaded["robot"], "piper")
            self.assertEqual(loaded["perception"]["locate_noise_m"], 0.002)


if __name__ == "__main__":
    unittest.main()
