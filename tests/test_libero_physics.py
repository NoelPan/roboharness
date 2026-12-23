"""Physical regression checks for native LIBERO contact and articulation."""

import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("MUJOCO_GL", "osmesa")

from scripts.audit_libero_physics import (drawer_limit_test, drawer_test, force_test, handle_test,
                                        load_catalog, make_physics_gallery, measure, support_probe)


class LiberoPhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = {row["number"]: row for row in load_catalog()}
        cls.measurements = {number: measure(row) for number, row in cls.catalog.items()}

    def test_native_free_objects_respond_to_force_and_fixtures_stay_fixed(self):
        self.assertEqual(len(self.catalog), 26)
        for number, row in self.catalog.items():
            with self.subTest(number=number):
                test = force_test(row, self.measurements[number])
                self.assertTrue(test["finite"])
                self.assertEqual(test["warnings"], 0)
                if row["attachment"]["placement"] == "movable":
                    self.assertTrue(test["supported_by_table"])
                    self.assertGreater(test["force_response_norm_mm"], 5)
                    self.assertLess(test["passive_drift_mm"], 5)
                else:
                    self.assertLess(test["force_response_norm_mm"], .001)

    def test_three_cups_grasp_by_handle_lift_and_discharge_rigid_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            for number in (68, 69, 71):
                with self.subTest(number=number):
                    test = handle_test(self.catalog[number], self.measurements[number], Path(directory))
                    self.assertTrue(test["grasp_contact"]["bilateral"])
                    self.assertTrue(test["lift_contact"]["bilateral"])
                    self.assertTrue(test["tilt_contact"]["bilateral"])
                    self.assertGreater(test["lift_mm"], 100)
                    self.assertGreater(test["tilt_deg"], 100)
                    beads = test["rigid_bead_probe"]
                    self.assertEqual(beads["retained_at_rest"], 25)
                    self.assertEqual(beads["retained_after_upright_lift"], 25)
                    self.assertLessEqual(beads["retained_after_tilt"], 5)

    def test_each_drawer_opens_by_handle_retains_payload_and_closes_independently(self):
        with tempfile.TemporaryDirectory() as directory:
            tests = drawer_test(self.catalog[14], self.measurements[14], Path(directory))
        self.assertEqual(len(tests), 3)
        for test in tests:
            with self.subTest(level=test["level"]):
                self.assertTrue(test["grasp_contact"]["bilateral"])
                self.assertTrue(test["opened_contact"]["bilateral"])
                self.assertGreater(test["opening_mm"], 100)
                self.assertLess(abs(test["closed_position_mm"]), 5)
                self.assertEqual(test["payload_retained_after_open"], 4)
                self.assertTrue(all(abs(value) < .1 for value in test["other_drawer_positions_mm"].values()))
        for test in drawer_limit_test(self.catalog[14], self.measurements[14]):
            self.assertGreaterEqual(test["lower_position_mm"], -162)
            self.assertLessEqual(test["lower_position_mm"], -159)
            self.assertGreaterEqual(test["upper_position_mm"], -5)
            self.assertLessEqual(test["upper_position_mm"], 12)

    def test_pan_handle_lifts_and_vessels_have_actual_support_surfaces(self):
        with tempfile.TemporaryDirectory() as directory:
            test = handle_test(self.catalog[56], self.measurements[56], Path(directory))
        self.assertTrue(test["grasp_contact"]["bilateral"])
        self.assertTrue(test["lift_contact"]["bilateral"])
        self.assertGreater(test["lift_clearance_mm"], 30)
        for number in (56, 57, 58, 59, 61, 63, 64):
            with self.subTest(number=number):
                probe = support_probe(self.catalog[number], self.measurements[number])
                self.assertTrue(probe["support_contacts"])
                self.assertEqual(probe["entry"], "open_top")
        for number in (70, 77, 78, 80):
            with self.subTest(number=number):
                probe = support_probe(self.catalog[number], self.measurements[number])
                self.assertTrue(probe["support_contacts"])
                self.assertEqual(probe["entry"], "top_surface")

    def test_physics_gallery_keeps_19_free_joints_and_all_native_instances(self):
        import mujoco
        from sim.localization import register_instances

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "physics.xml"
            result = make_physics_gallery(list(self.catalog.values()), list(self.measurements.values()), path)
            model = mujoco.MjModel.from_xml_path(str(path))
        self.assertEqual(result["free_joints"], 19)
        self.assertEqual(len(register_instances(model)), 26)
        self.assertEqual(model.njnt, 22)
        self.assertAlmostEqual(model.opt.gravity[2], -9.81)
        self.assertEqual(result["warnings"], 0)


if __name__ == "__main__":
    unittest.main()
