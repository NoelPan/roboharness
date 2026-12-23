"""Real load/contact tests for the 2 kg per-arm simulation preset."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np

from bridge.mujoco import MuJoCoBridge
from bridge.protocol import ToolCall
from harness.events import EventLog
from harness.tools import HarnessToolSuite
from scripts.apply_libero_masses import ASSETS
from scripts.audit_libero_physics import load_catalog
from scripts.check_robot_payload import make_scene, run_payload_test
from sim.config import CONTROL_DEFAULTS, default_sim_config
from sim.geometry import euler_matrix
from sim.motion import Motion
from sim.simulation import Simulation


class RobotPayloadTests(unittest.TestCase):
    def test_estimated_masses_preserve_collision_shape_com_and_scale_inertia(self):
        profile = json.loads((ASSETS / "mass_profile.json").read_text())
        entries = {row["number"]: row for row in load_catalog()}
        for estimate in profile["models"]:
            with self.subTest(number=estimate["number"]):
                path = ASSETS / entries[estimate["number"]]["attachment"]["xml"]
                current = mujoco.MjModel.from_xml_path(str(path))
                root = ET.parse(path).getroot()
                node = root.find("worldbody/body[@name='object']")
                node.remove(node.find("inertial"))
                for asset in root.findall("asset/*[@file]"):
                    asset.set("file", str((path.parent / asset.get("file")).resolve()))
                upstream = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
                factor = estimate["mass_kg"] / upstream.body_mass[1]
                self.assertAlmostEqual(current.body_mass[1], estimate["mass_kg"], places=10)
                np.testing.assert_allclose(current.body_inertia[1], upstream.body_inertia[1] * factor, rtol=1e-10)
                np.testing.assert_allclose(current.body_ipos[1], upstream.body_ipos[1], atol=1e-12)
                np.testing.assert_array_equal(current.geom_size, upstream.geom_size)

    def test_over_two_kg_can_grip_and_lift_through_the_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory) / "overload.xml"
            make_scene("x5", 2.01, scene)
            sim = Simulation(scene, CONTROL_DEFAULTS, EventLog(), robot="x5")
            bridge = None
            try:
                sim.hold(.6)
                arm = sim.arms["right"]
                item = next(iter(sim.instances.values()))
                target = sim.data.xpos[item.body].copy()
                motion = Motion(sim, arm.name)
                motion.set_opening(arm.max_opening_m)
                motion.move_pose((arm.tcp, arm.tcp_rotation), target + [0, 0, .11],
                                 euler_matrix([180, 0, -90]), path="joint", allow_half_turn=True)
                rotation = arm.tcp_rotation.copy()
                motion.move_pose((arm.tcp, arm.tcp_rotation), target, rotation, path="line")
                bridge = MuJoCoBridge(default_sim_config(), events=sim.events, demo=True, simulation=sim)
                suite = HarnessToolSuite(bridge, sim.events, static_info=bridge.get_info("static").payload["static"])
                tools = suite.for_task("payload-test")

                def call(name, arguments):
                    with redirect_stdout(io.StringIO()):
                        result, _ = tools.dispatch(
                            ToolCall(tools.next_call_id(), name, arguments),
                            {"task_id": "payload-test"},
                        )
                    self.assertNotEqual(result["status"], "error", result)
                    self.assertEqual(result.get("executed", "full"), "full", result)
                    return result

                call("show", {})
                before = sim.step_count
                self.assertEqual(arm.capabilities()["max_payload_kg"], 2.0)
                self.assertGreater(sim.model.body_subtreemass[item.body], arm.max_payload_kg)
                grip = call("grip", {"arm": arm.name, "opening_m": arm.min_opening_m})
                self.assertGreater(sim.step_count, before)
                self.assertEqual(grip["held_object_id"], item.id)
                self.assertEqual(grip["contact"]["bilateral_object_id"], item.id)
                lifted = call("move", {"arm": arm.name, "position_m": (target + [0, 0, .10]).tolist(),
                                       "path": "line"})
                self.assertEqual(lifted["held_object_id"], item.id)
                sim.hold(.5)
                self.assertGreater(sim.data.xpos[item.body, 2] - target[2], .08)
                self.assertFalse(sim.grasp_warnings)
            finally:
                if bridge is not None:
                    bridge.close()
                sim.close()

    def test_supported_robots_lift_two_kg_through_contact_and_hold_it(self):
        with tempfile.TemporaryDirectory() as directory:
            for robot in ("x5", "piper"):
                with self.subTest(robot=robot):
                    result = run_payload_test(robot, Path(directory), hold_seconds=10)
                    self.assertEqual(result["status"], "pass", result)
                    self.assertEqual(result["mass_kg"], 2.0)
                    self.assertEqual(result["max_payload_kg"], 2.0)
                    self.assertFalse(result["object_weld"])
                    self.assertEqual(result["object_gravity_compensation"], 0)
                    self.assertTrue(result["robot_gravity_compensation_through_actuators"])
                    self.assertGreater(result["minimum_hold_lift_mm"], 80)
                    self.assertLessEqual(result["peak_joint_force_fraction"], 1)
                    self.assertFalse(result["grasp_warnings"])


if __name__ == "__main__":
    unittest.main()
