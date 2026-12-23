"""End-to-end MuJoCo integration tests: sim/backend.py, sim/server.py owner thread, Piper/X5 demos, HTTP & CLI."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("MUJOCO_GL", "osmesa")

import httpx

from bridge.http_client import HttpBridge
from bridge.http_server import BridgeHTTPServer
from bridge.mujoco import MuJoCoBridge
from harness.cli import main as cli_main
from harness.config import DEFAULTS, validate_bridge_config
from harness.demo_policy import DemoGateway, PIPER_TASK, RED_BOX_TASK
from harness.episode import Harness
from harness.events import EventLog
from harness.session import run_session
from sim.config import default_sim_config, validate_sim_config
from sim.locator import LocatorClient
from sim.server import OwnedThreadMuJoCoProxy


BLOCKS_SCENE = str(Path(__file__).resolve().parent / "fixtures" / "piper_blocks.xml")


def _sim_cfg(**overrides):
    cfg = default_sim_config()
    for key, value in overrides.items():
        if key in ("perception", "control") and isinstance(value, dict):
            cfg[key].update(value)
        else:
            cfg[key] = value
    return validate_sim_config(cfg, require_locator_auth=False)


class MuJoCoBridgeTests(unittest.TestCase):
    def test_get_info_show_locate_and_freshness_drift(self):
        bridge = MuJoCoBridge(_sim_cfg(scene=BLOCKS_SCENE), demo=True)
        try:
            bridge.warmup()
            info_all = bridge.get_info("all").payload
            self.assertEqual(info_all["status"], "ok")
            self.assertEqual(info_all["static"]["backend"], "mujoco")
            self.assertEqual(info_all["static"]["robot"], "x5")
            self.assertIn("left", info_all["static"]["arms"])
            self.assertIn("right", info_all["static"]["arms"])
            self.assertIn("coordinate_frame", info_all["static"])
            self.assertIn("arms", info_all["state"])
            # Enriched physical geometry & camera axes metadata
            left_arm = info_all["static"]["arms"]["left"]
            right_arm = info_all["static"]["arms"]["right"]
            self.assertEqual(left_arm["base_position_m"], [-0.3, 0, 0.765])
            self.assertEqual(right_arm["base_position_m"], [0.3, 0, 0.765])
            self.assertGreater(left_arm["fingertip_offset_along_approach_m"], 0.005)
            self.assertGreater(left_arm["pad_length_m"], 0.01)
            self.assertGreater(left_arm["pad_width_m"], 0.01)
            self.assertGreater(left_arm["finger_outer_thickness_m"], 0.002)
            head_cam = info_all["static"]["cameras"][info_all["static"]["default_camera"]]
            self.assertEqual(head_cam["image_right_dir"], [1.0, 0, 0])
            self.assertIn("image_down_dir", head_cam)
            self.assertIn("view_forward_dir", head_cam)
            wrist_cam = info_all["static"]["cameras"]["left_wrist"]
            self.assertEqual(wrist_cam["arm"], "left")
            self.assertIn("image_right_tcp", wrist_cam)
            self.assertIn("image_down_tcp", wrist_cam)
            self.assertIn("view_forward_tcp", wrist_cam)

            shown = bridge.show()
            self.assertEqual(shown.payload["status"], "ok")
            self.assertNotIn("snapshot_id", shown.payload)
            self.assertTrue(shown.images and shown.images[0].startswith(b"\xff\xd8"))

            loc = bridge.locate("红色方块")
            self.assertEqual(loc.payload["status"], "found")
            self.assertNotIn("snapshot_id", loc.payload)
            self.assertEqual(len(loc.payload["objects"]), 1)

            cube = next(
                item for item in bridge.sim.instances.values() if bridge.sim.model.body(item.body).name == "cube_red"
            )
            bridge.sim.data.qpos[cube.free_address] += 0.05
            bridge.sim.forward()
            # Default check_target_drift=False skips located-object drift check to avoid false triggers in dynamic scenes
            self.assertFalse(bridge.backend.check_target_drift)
            bridge.backend._check_freshness({"arm": "left", "position_m": [0.0, 0.25, 0.9]}, bridge.sim.arms["left"])
            # When enabled via config, located-object drift triggers stale_observation
            bridge.backend.check_target_drift = True
            stale = bridge.move({"arm": "left", "position_m": [0.0, 0.25, 0.9]})
            self.assertEqual(stale.payload["status"], "error")
            self.assertEqual(stale.payload["code"], "stale_observation")
            # Error message clearly identifies the drifted object and magnitude without leaking internal snapshot_id
            self.assertIn("红色方块", stale.payload["message"])
            self.assertIn("mm", stale.payload["message"])
            self.assertNotIn("obs-", stale.payload["message"])
            with self.assertRaises(ValueError):
                _sim_cfg(scene=BLOCKS_SCENE, perception={"check_target_drift": "yes"})
        finally:
            bridge.close()

    def test_backend_shared_step_snapshot_and_freshness_clear_on_end_task(self):
        bridge = MuJoCoBridge(
            _sim_cfg(scene=BLOCKS_SCENE, perception={"check_target_drift": True}),
            demo=True,
        )
        try:
            bridge.warmup()
            bridge.begin_task("task-1", "后端内部共享快照与漂移检测")
            bridge.begin_step(1, 0, shared_snapshot=True)
            shown = bridge.show(call_id=1, batch_id=1, step=0, task_id="task-1")
            self.assertEqual(shown.payload["status"], "ok")
            captures_after_show = bridge.backend.captures
            first_loc = bridge.locate("红色方块", call_id=2, batch_id=1, step=0, task_id="task-1")
            self.assertEqual(first_loc.payload["status"], "found")
            # Backend reused the same step snapshot internally without frontend passing snapshot_id.
            self.assertEqual(bridge.backend.captures, captures_after_show)
            bridge.end_step()

            bridge.begin_step(2, 0, shared_snapshot=False)
            cube = next(
                item for item in bridge.sim.instances.values() if bridge.sim.model.body(item.body).name == "cube_red"
            )
            bridge.sim.data.qpos[cube.free_address] += 0.05
            bridge.sim.forward()
            stale = bridge.move({"arm": "left", "position_m": [0.0, 0.25, 0.9]}, call_id=4, batch_id=2, step=0, task_id="task-1")
            self.assertEqual(stale.payload["status"], "error")
            self.assertEqual(stale.payload["code"], "stale_observation")
            bridge.end_step()

            bridge.end_task("task-1")
            self.assertEqual(bridge.backend.snapshots, {})
            self.assertEqual(bridge.backend.located, {})
        finally:
            bridge.close()

    def test_measure_maps_normalized_points_to_world_and_enforces_freshness(self):
        import numpy as np
        from sim.perception import instance_pixels

        bridge = MuJoCoBridge(_sim_cfg(scene=BLOCKS_SCENE), demo=True)
        try:
            bridge.warmup()
            info_all = bridge.get_info("all").payload
            self.assertTrue(info_all["static"]["capabilities"]["measure"])

            # Measuring before any show() must fail with stale_observation
            unshown = bridge.measure([{"xy": [0.5, 0.5]}])
            self.assertEqual(unshown.payload["status"], "error")
            self.assertEqual(unshown.payload["code"], "stale_observation")

            shown = bridge.show()
            self.assertEqual(shown.payload["status"], "ok")
            cam = shown.payload["camera"]

            # Measuring a camera that has not been shown must also fail
            other_cam = next(c for c in bridge.sim.cameras if c != cam)
            unshown_other = bridge.measure([{"xy": [0.5, 0.5]}], camera=other_cam)
            self.assertEqual(unshown_other.payload["status"], "error")
            self.assertEqual(unshown_other.payload["code"], "stale_observation")

            # Project a pixel on cube_red from the actual snapshot and verify 3D world coordinates
            snap = bridge.backend.snapshots[bridge.backend.observation_id]
            view = snap.views[cam]
            height, width = view.depth.shape
            cube_key, cube = next(
                (k, item) for k, item in bridge.sim.instances.items() if bridge.sim.model.body(item.body).name == "cube_red"
            )
            bridge.backend.observer.renderer.update_scene(bridge.sim.data, camera=cam)
            bridge.backend.observer.renderer.enable_segmentation_rendering()
            try:
                seg = bridge.backend.observer.renderer.render()
            finally:
                bridge.backend.observer.renderer.disable_segmentation_rendering()
            ys, xs = instance_pixels(seg, {cube_key: cube})[cube_key]
            idx = int(np.argmin((xs - np.median(xs)) ** 2 + (ys - np.median(ys)) ** 2))
            x_norm = float(xs[idx]) / float(width - 1)
            y_norm = float(ys[idx]) / float(height - 1)

            measured = bridge.measure(
                [{"xy": [x_norm, y_norm], "label": "red_cube"}],
                camera=cam,
                annotate=True,
            )
            self.assertEqual(measured.payload["status"], "ok")
            self.assertTrue(measured.payload["annotated"])
            self.assertEqual(len(measured.images), 1)
            self.assertTrue(measured.images[0].startswith(b"\xff\xd8"))
            self.assertNotEqual(measured.images[0], shown.images[0])
            pt = measured.payload["points"][0]
            self.assertEqual(pt["status"], "ok")
            self.assertEqual(pt["label"], "red_cube")
            self.assertGreater(pt["depth_m"], 0.0)
            self.assertIn("normal_world", pt)
            self.assertAlmostEqual(float(np.linalg.norm(pt["normal_world"])), 1.0, places=3)
            # Measure a flat tabletop point and verify normal_world points upward [0, 0, 1]
            table_res = bridge.measure([{"xy": [0.5, 0.2], "label": "table"}], camera=cam)
            if table_res.payload["points"][0]["status"] == "ok" and "normal_world" in table_res.payload["points"][0]:
                self.assertGreater(table_res.payload["points"][0]["normal_world"][2], 0.9)
            true_pos = bridge.sim.data.xpos[cube.body]
            # Depth hits the visible surface of the 5 cm cube (half-diagonal ~4.3 cm)
            self.assertLess(float(np.linalg.norm(np.asarray(pt["position_m"]) - true_pos)), 0.045)

            # After an arm action, the prior show frame expires until show() is called again
            grip_res = bridge.grip({"arm": "left", "opening_m": 0.05})
            self.assertNotEqual(grip_res.payload["status"], "error")
            after_action = bridge.measure([{"xy": [x_norm, y_norm]}], camera=cam)
            self.assertEqual(after_action.payload["status"], "error")
            self.assertEqual(after_action.payload["code"], "stale_observation")

            bridge.show(cam)
            refreshed = bridge.measure([{"xy": [x_norm, y_norm]}], camera=cam)
            self.assertEqual(refreshed.payload["status"], "ok")

            # Two-point vector measurement (parallel with single-point measurement)
            import math
            from sim.perception import measure_vector_3d

            v_x = measure_vector_3d([0.0, 0.0, 0.0], [0.2, 0.0, 0.0])
            self.assertEqual(v_x["status"], "ok")
            self.assertAlmostEqual(v_x["length_m"], 0.2, places=6)
            self.assertAlmostEqual(v_x["yaw_deg"], 0.0, places=4)
            self.assertAlmostEqual(v_x["elevation_deg"], 0.0, places=4)

            v_diag = measure_vector_3d([0.0, 0.0, 0.0], [0.1, 0.1, math.sqrt(2.0) * 0.1])
            self.assertAlmostEqual(v_diag["yaw_deg"], 45.0, places=4)
            self.assertAlmostEqual(v_diag["elevation_deg"], 45.0, places=4)

            v_down = measure_vector_3d([0.1, 0.2, 0.9], [0.1, 0.2, 0.8])
            self.assertAlmostEqual(v_down["elevation_deg"], -90.0, places=4)
            self.assertEqual(measure_vector_3d([0.1, 0.2, 0.8], [0.1, 0.2, 0.8])["status"], "degenerate")

            # Live MuJoCo vector measurement (vectors only + combined points & vectors)
            vec_only = bridge.measure(
                vectors=[{"point1": [0.35, 0.5], "point2": [0.65, 0.5], "label": "table_x"}],
                camera=cam,
                annotate=True,
            )
            self.assertEqual(vec_only.payload["status"], "ok")
            self.assertNotIn("points", vec_only.payload)
            self.assertTrue(vec_only.payload["annotated"])
            self.assertEqual(len(vec_only.images), 1)
            self.assertNotEqual(vec_only.images[0], shown.images[0])
            v0 = vec_only.payload["vectors"][0]
            self.assertEqual(v0["status"], "ok")
            self.assertEqual(v0["label"], "table_x")
            expected_delta = np.asarray(v0["point2_position_m"]) - np.asarray(v0["point1_position_m"])
            expected_len = float(np.linalg.norm(expected_delta))
            self.assertAlmostEqual(v0["length_m"], expected_len, delta=0.0005)
            self.assertAlmostEqual(float(np.linalg.norm(v0["direction_world"])), 1.0, places=3)
            # Head camera image_right_dir is +X, so moving from x=0.35 to x=0.65 on the tabletop points along +X (yaw ~ 0)
            self.assertAlmostEqual(v0["yaw_deg"], 0.0, delta=3.0)
            self.assertAlmostEqual(v0["elevation_deg"], 0.0, delta=3.0)

            combined = bridge.measure(
                points=[{"xy": [0.5, 0.5], "label": "center"}],
                vectors=[
                    {"point1": [0.5, 0.5], "point2": [0.5, 0.5], "label": "zero_vec"},
                ],
                camera=cam,
            )
            self.assertEqual(combined.payload["status"], "partial")
            self.assertEqual(combined.payload["points"][0]["status"], "ok")
            self.assertEqual(combined.payload["vectors"][0]["status"], "degenerate")
            self.assertEqual(combined.payload["vectors"][0]["length_m"], 0)
            self.assertNotIn("direction_world", combined.payload["vectors"][0])

            # Validation errors: neither points nor vectors, or 3D coords passed to point1
            empty_err = bridge.measure(camera=cam)
            self.assertEqual(empty_err.payload["status"], "error")
            self.assertEqual(empty_err.payload["code"], "invalid_arguments")
            bad_3d = bridge.measure(
                vectors=[{"point1": [0.1, 0.2, 0.8], "point2": [0.5, 0.5]}],
                camera=cam,
            )
            self.assertEqual(bad_3d.payload["status"], "error")
            self.assertEqual(bad_3d.payload["code"], "invalid_arguments")
        finally:
            bridge.close()

    def test_locator_client_keeps_simulation_running_while_waiting(self):
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "status": "found",
                                        "matches": [{"description": "红色方块", "ids": ["obj-1"]}],
                                        "unresolved": [],
                                    }
                                ),
                            },
                        }
                    ]
                },
            )

        provider = default_sim_config()["locator_provider"]
        provider.update({"base_url": "https://api.example.com/v1", "api_key": "sk-test", "model": "loc-v1"})
        client = LocatorClient(provider)
        mock_http = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            with patch.object(client, "_get_client", return_value=mock_http):
                bridge = MuJoCoBridge(_sim_cfg(scene=BLOCKS_SCENE), locator=client)
                try:
                    bridge.show()
                    res = bridge.locate("红色方块")
                    self.assertEqual(res.payload["status"], "found")
                    self.assertEqual(len(res.payload["objects"]), 1)
                finally:
                    bridge.close()
        finally:
            mock_http.close()
            client.close()

    def test_x5_pick_and_place_demo_and_check_api(self):
        bridge = MuJoCoBridge(_sim_cfg(scene=BLOCKS_SCENE), demo=True)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                harness = Harness(bridge, DemoGateway(), DEFAULTS, EventLog(), skills_dir=Path(tmp))
                bridge.warmup()
                with redirect_stdout(io.StringIO()):
                    check = harness.check_api()
                    self.assertTrue(check["success"], check)
                    result = harness.run_task(RED_BOX_TASK)
                self.assertTrue(result["success"], result)
                self.assertTrue(result["evaluation"]["truth_success"], result["evaluation"])
                self.assertGreater(result["actions_executed"], 0)
        finally:
            bridge.close()

    def test_piper_dual_arm_concurrent_demo(self):
        bridge = MuJoCoBridge(_sim_cfg(scene=BLOCKS_SCENE, robot="piper"), demo=True)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                harness = Harness(bridge, DemoGateway(), DEFAULTS, EventLog(), skills_dir=Path(tmp))
                bridge.warmup()
                with redirect_stdout(io.StringIO()):
                    result = harness.run_task(PIPER_TASK)
                self.assertTrue(result["success"], result)
        finally:
            bridge.close()

    def test_owned_thread_mujoco_http_server_and_cli_backend_url(self):
        proxy = OwnedThreadMuJoCoProxy(_sim_cfg(scene="template"), demo=True)
        server = BridgeHTTPServer(proxy, host="127.0.0.1", port=0)
        url = server.start_background()
        http_bridge = HttpBridge(validate_bridge_config({"type": "http", "base_url": url}))
        try:
            with tempfile.TemporaryDirectory() as tmp:
                harness = Harness(http_bridge, DemoGateway(), DEFAULTS, EventLog(), skills_dir=Path(tmp))
                with redirect_stdout(io.StringIO()):
                    check = harness.check_api()
                self.assertTrue(check["success"], check)
                self.assertIn("measure", harness.tool_specs)
                shown = http_bridge.show()
                self.assertEqual(shown.payload["status"], "ok")
                measured = http_bridge.measure([{"xy": [0.5, 0.5], "label": "mid"}], annotate=True)
                self.assertEqual(measured.payload["status"], "ok")
                self.assertEqual(len(measured.images), 1)
                self.assertEqual(measured.payload["points"][0]["status"], "ok")
                vec_measured = http_bridge.measure(
                    vectors=[{"point1": [0.35, 0.5], "point2": [0.65, 0.5], "label": "span"}],
                    annotate=True,
                )
                self.assertEqual(vec_measured.payload["status"], "ok")
                self.assertEqual(len(vec_measured.images), 1)
                self.assertEqual(vec_measured.payload["vectors"][0]["status"], "ok")
                self.assertGreater(vec_measured.payload["vectors"][0]["length_m"], 0.0)

                # Verify CLI --backend-url overrides root config cleanly even when config.json defaults to mujoco
                cfg_path = Path(tmp) / "config.json"
                cfg_path.write_text(json.dumps(DEFAULTS), encoding="utf-8")
                with redirect_stdout(io.StringIO()):
                    code = cli_main(["--config", str(cfg_path), "--backend-url", url, "--demo", "--once", "--task", "查看桌面"])
                self.assertEqual(code, 0)
        finally:
            http_bridge.close()
            server.close()
            proxy.close()

    def test_cli_demo_once_and_session_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim_cfg_path = Path(tmp) / "sim_config.json"
            sim_cfg_path.write_text(json.dumps({"scene": "template", "viewer": False}), encoding="utf-8")
            cfg_path = Path(tmp) / "config.json"
            cfg = {**DEFAULTS, "bridge": {"type": "mujoco", "config": str(sim_cfg_path)}}
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                code = cli_main(["--config", str(cfg_path), "--demo", "--once", "--task", "查看桌面"])
            self.assertEqual(code, 0)

            with redirect_stdout(io.StringIO()):
                session_res = run_session(cfg, demo=True, once=True, initial_task="查看桌面")
            self.assertTrue(session_res["success"])

            buf = io.StringIO()
            with redirect_stdout(buf):
                code_dbg = cli_main(["--config", str(cfg_path), "--demo", "--once", "--debug", "--task", "查看桌面"])
            self.assertEqual(code_dbg, 0)
            self.assertIn("[DEBUG] 调试模式已开启", buf.getvalue())
            self.assertIn("[DEBUG] 调用 ·", buf.getvalue())
            self.assertIn("[DEBUG] 回执 ·", buf.getvalue())

    def test_mujoco_debug_measure_populates_and_renders_3d_viewer_markers(self):
        import contextlib
        import mujoco

        bridge = MuJoCoBridge(_sim_cfg(scene=BLOCKS_SCENE), demo=True, debug=True)
        try:
            bridge.warmup()
            bridge.begin_task("task-dbg", "measure 3D 可视化测试")
            bridge.show()
            res = bridge.measure(
                [{"xy": [0.5, 0.5], "label": "center_pt"}, {"xy": [0.35, 0.6], "label": "side_pt"}],
                annotate=False,
            )
            self.assertEqual(res.payload["status"], "ok")
            self.assertEqual(len(bridge.sim._debug_markers), 2)
            self.assertEqual(bridge.sim._debug_markers[0]["label"], "P0:center_pt")
            self.assertEqual(bridge.sim._debug_markers[1]["label"], "P1:side_pt")

            # Verify _render_debug_markers_locked populates a real MuJoCo MjvScene cleanly
            fake_scn = mujoco.MjvScene(bridge.sim.model, maxgeom=64)

            class FakeViewer:
                user_scn = fake_scn

                def is_running(self):
                    return True

                @contextlib.contextmanager
                def lock(self):
                    yield

            bridge.sim.viewer = FakeViewer()
            try:
                bridge.sim._render_debug_markers_locked()
                self.assertEqual(fake_scn.ngeom, 4)  # 2 spheres + 2 vertical pins
                self.assertEqual(fake_scn.geoms[0].label, "P0:center_pt")
                self.assertEqual(fake_scn.geoms[2].label, "P1:side_pt")
            finally:
                bridge.sim.viewer = None

            # Vector measurement adds start sphere + end sphere + arrow (3 geoms)
            vec_res = bridge.measure(
                points=[{"xy": [0.5, 0.5], "label": "origin"}],
                vectors=[{"point1": [0.35, 0.5], "point2": [0.65, 0.5], "label": "axis_x"}],
                annotate=False,
            )
            self.assertEqual(vec_res.payload["status"], "ok")
            self.assertEqual(len(bridge.sim._debug_markers), 2)
            self.assertIn("to_pos", bridge.sim._debug_markers[1])
            bridge.sim.viewer = FakeViewer()
            try:
                bridge.sim._render_debug_markers_locked()
                self.assertEqual(fake_scn.ngeom, 5)  # 2 (point) + 3 (vector start/end/arrow)
                self.assertEqual(fake_scn.geoms[0].label, "P0:origin")
                self.assertEqual(fake_scn.geoms[2].label, "V0:axis_x")
            finally:
                bridge.sim.viewer = None

            # Starting a new task clears old debug markers
            bridge.begin_task("task-dbg-2", "下一个任务")
            self.assertEqual(bridge.sim._debug_markers, [])
        finally:
            bridge.close()

    def test_relative_translation_speed_scale_wait_and_articulated_stale_exemption(self):
        import numpy as np

        bridge = MuJoCoBridge(
            _sim_cfg(scene="pantry", perception={"check_target_drift": True}),
            demo=True,
        )
        try:
            bridge.warmup()
            bridge.begin_task("task-ext", "相对平移、降速、等待与抽屉铰接防误报测试")

            # 1. Mutual exclusion between position_m and relative_translation
            bad = bridge.move(
                {
                    "arm": "left",
                    "position_m": [-0.2, 0.25, 0.95],
                    "relative_translation": {"frame": "world", "delta_m": [0.0, 0.0, 0.02]},
                }
            )
            self.assertEqual(bad.payload["status"], "error")
            self.assertEqual(bad.payload["code"], "invalid_arguments")

            # 2. Relative translation in world frame + speed_scale comparison
            p_start = bridge.sim.arms["left"].tcp.copy()
            fast = bridge.move(
                {
                    "arm": "left",
                    "relative_translation": {"frame": "world", "delta_m": [0.0, 0.0, 0.04]},
                    "speed_scale": 1.0,
                }
            )
            self.assertEqual(fast.payload["status"], "ok", fast.payload)
            self.assertAlmostEqual(bridge.sim.arms["left"].tcp[2] - p_start[2], 0.04, delta=0.004)
            fast_steps = fast.payload["steps_used"]

            slow = bridge.move(
                {
                    "arm": "left",
                    "relative_translation": {"frame": "world", "delta_m": [0.0, 0.0, -0.04]},
                    "speed_scale": 0.4,
                }
            )
            self.assertEqual(slow.payload["status"], "ok", slow.payload)
            self.assertGreater(slow.payload["steps_used"], fast_steps)

            # 3. Relative translation in TCP frame
            arm = bridge.sim.arms["left"]
            p0, r0 = arm.tcp.copy(), arm.tcp_rotation.copy()
            delta_tcp = np.array([0.0, 0.0, 0.02])
            expected_world = p0 + r0 @ delta_tcp
            tcp_move = bridge.move(
                {
                    "arm": "left",
                    "relative_translation": {"frame": "tcp", "delta_m": delta_tcp.tolist()},
                }
            )
            self.assertEqual(tcp_move.payload["status"], "ok", tcp_move.payload)
            self.assertLess(float(np.linalg.norm(arm.tcp - expected_world)), 0.004)

            # 4. wait() steps MuJoCo physics deterministically and returns live state
            before_steps = bridge.sim.step_count
            wait_res = bridge.wait(0.2)
            self.assertEqual(wait_res.payload["status"], "ok")
            self.assertAlmostEqual(wait_res.payload["waited_s"], 0.2, places=2)
            self.assertIn("state", wait_res.payload)
            expected_ticks = round(0.2 / bridge.sim.model.opt.timestep)
            self.assertGreaterEqual(bridge.sim.step_count - before_steps, expected_ticks)

            # 5. Articulated drawer handle exemption: locate handle, simulate bilateral contact,
            #    slide drawer > 8 mm, and ensure absolute move is NOT falsely blocked while gripped.
            bridge.show("cam_drawers")
            handle_key, handle_inst = next(
                (k, inst)
                for k, inst in bridge.sim.instances.items()
                if bridge.sim.model.body(inst.body).name == "scanned_cabinet_top_handle"
            )
            self.assertIsNone(handle_inst.free_address)
            bridge.backend.located[handle_key] = bridge.backend.observation_id
            bridge.backend.located_labels[handle_key] = "木柜上层抽屉把手"

            # Slide the top drawer out by 4 cm (> 8 mm drift threshold)
            drawer_jnt = bridge.sim.model.joint("top_level").id
            bridge.sim.data.qpos[bridge.sim.model.jnt_qposadr[drawer_jnt]] = -0.04
            bridge.sim.forward()

            # Without gripper contact, absolute move SHOULD fail with stale_observation naming the handle
            stale_unheld = bridge.move({"arm": "left", "position_m": [-0.25, 0.25, 0.98]})
            self.assertEqual(stale_unheld.payload["status"], "error")
            self.assertEqual(stale_unheld.payload["code"], "stale_observation")
            self.assertIn("木柜上层抽屉把手", stale_unheld.payload["message"])

            # While actively contacted by gripper pads, articulated handle is exempt from stale_observation
            fake_contact = {
                "forces_n": {"left": 2.0, "right": 2.0},
                "contacts": {"left": [handle_key], "right": [handle_key]},
                "status": "bilateral_contact",
                "bilateral_object_id": handle_key,
            }
            with patch.object(bridge.sim.arms["left"], "pad_feedback", return_value=fake_contact):
                engaged_ids = bridge.backend._engaged_instance_ids()
                self.assertIn(handle_key, engaged_ids)
                bridge.backend._check_freshness({"arm": "left", "position_m": [-0.25, 0.25, 0.98]}, bridge.sim.arms["left"])
        finally:
            bridge.close()

    def test_poll_warnings_collapses_slip_before_drop_and_omits_duplicate_arm_prefix(self):
        bridge = MuJoCoBridge(_sim_cfg(scene=BLOCKS_SCENE), demo=True)
        try:
            items = list(bridge.sim.instances.values())
            item_a, item_b = items[0], items[1]
            bridge.sim.arms["left"].report_grasp_issue(item_a, "grasp_slipped", "持物发生滑移，请确认夹持和物体位置")
            bridge.sim.arms["left"].report_grasp_issue(item_a, "object_dropped", "物体滑落，请重新观察、定位并尝试抓取")
            bridge.sim.arms["right"].report_grasp_issue(item_b, "grasp_slipped", "持物发生滑移，请确认夹持和物体位置")
            warnings = bridge.poll_warnings()
            self.assertEqual(
                warnings,
                [
                    {"code": "object_dropped", "arm": "left", "message": "物体滑落，请重新观察、定位并尝试抓取"},
                    {"code": "grasp_slipped", "arm": "right", "message": "持物发生滑移，请确认夹持和物体位置"},
                ],
            )
            for w in warnings:
                self.assertFalse(w["message"].startswith(w["arm"]))
        finally:
            bridge.close()

    def test_concurrent_step_fault_attributes_only_faulty_action_and_narrates_joint_tracking(self):
        from bridge.protocol import ToolBatch
        from harness.protocol import Decision
        from sim.simulation import JointTrackingError
        from tests.test_harness_tools_and_loop import ScriptedGateway

        bridge = MuJoCoBridge(_sim_cfg(scene=BLOCKS_SCENE), demo=True)
        try:
            bridge.warmup()
            state = bridge.sim.read_state()["arms"]
            left_pos = list(state["left"]["tcp"]["position_m"])
            right_pos = list(state["right"]["tcp"]["position_m"])
            left_goal = [left_pos[0], left_pos[1], left_pos[2] + 0.02]
            right_goal = [right_pos[0], right_pos[1], right_pos[2] + 0.02]

            # 1. Concurrent dual-arm move + grip: inject JointTrackingError on right arm after 1 physics step.
            real_step = bridge.sim.step
            injected = {"done": False}

            def step_with_right_tracking_fault(*args, **kwargs):
                real_step(*args, **kwargs)
                if not injected["done"] and bridge.sim.stage == "batch":
                    injected["done"] = True
                    raise JointTrackingError("right", 0.215)

            gateway = ScriptedGateway(
                [
                    lambda batch_id, _ctx: Decision(
                        batch=ToolBatch(
                            batch_id,
                            [
                                {"steps": 0, "name": "move", "arguments": {"arm": "left", "position_m": left_goal}},
                                {"steps": 0, "name": "move", "arguments": {"arm": "right", "position_m": right_goal}},
                                {"steps": 0, "name": "grip", "arguments": {"arm": "right", "opening_m": 0.04}},
                            ],
                        )
                    ),
                    # 2. Prepare-phase concurrent failure: index 0 valid, index 1 out_of_workspace
                    lambda batch_id, _ctx: Decision(
                        batch=ToolBatch(
                            batch_id,
                            [
                                {"steps": 0, "name": "move", "arguments": {"arm": "left", "position_m": left_goal}},
                                {"steps": 0, "name": "move", "arguments": {"arm": "right", "position_m": [9.0, 0.3, 0.9]}},
                            ],
                        )
                    ),
                    Decision(finish={"status": "completed"}),
                ]
            )
            events = EventLog()
            out = io.StringIO()
            with tempfile.TemporaryDirectory() as tmp:
                harness = Harness(bridge, gateway, DEFAULTS, events, skills_dir=Path(tmp))
                with patch.object(bridge.sim, "step", side_effect=step_with_right_tracking_fault):
                    with redirect_stdout(out):
                        res = harness.run_task("并发故障归因测试")

            self.assertTrue(res["success"])
            turns = gateway.seen_contexts[2]["turns"]

            # Turn 0: only right move has status="error"; left move & right grip are status="aborted"
            t0 = turns[0].result
            self.assertEqual(t0["status"], "error")
            self.assertEqual(t0["code"], "tracking_error")
            fb_left, fb_right, fb_grip = t0["feedback"]

            self.assertEqual(fb_left["status"], "aborted")
            self.assertEqual(fb_left["executed"], "partial")
            self.assertIn("actual", fb_left)
            self.assertNotIn("code", fb_left)
            self.assertNotIn("message", fb_left)

            self.assertEqual(fb_right["status"], "error")
            self.assertEqual(fb_right["code"], "tracking_error")
            self.assertEqual(fb_right["executed"], "partial")
            self.assertIn("right", fb_right["message"])
            self.assertIn("0.215 rad", fb_right["message"])
            self.assertIn("12.3 deg", fb_right["message"])
            self.assertIn("possible contact or obstruction", fb_right["message"])
            self.assertNotIn("blocked", fb_right)
            self.assertIn("actual", fb_right)
            self.assertIn("target", fb_right)

            self.assertEqual(fb_grip["status"], "aborted")
            self.assertEqual(fb_grip["executed"], "partial")
            self.assertIn("measured_opening_m", fb_grip)
            self.assertNotIn("code", fb_grip)
            self.assertNotIn("message", fb_grip)

            # Turn 1: prepare-phase out_of_workspace only faults index 1; index 0 is aborted with executed="none"
            t1 = turns[1].result
            self.assertEqual(t1["status"], "error")
            self.assertEqual(t1["code"], "out_of_workspace")
            fb1_left, fb1_right = t1["feedback"]
            self.assertEqual(fb1_left["status"], "aborted")
            self.assertEqual(fb1_left["executed"], "none")
            self.assertNotIn("message", fb1_left)
            self.assertEqual(fb1_right["status"], "error")
            self.assertEqual(fb1_right["code"], "out_of_workspace")
            self.assertEqual(fb1_right["executed"], "none")

            # Terminal WARN emitted exactly once per fault (not broadcast to aborted peers)
            warn_lines = [line for line in out.getvalue().splitlines() if "WARN ·" in line]
            tracking_warns = [line for line in warn_lines if "joint tracking error exceeded limit" in line]
            workspace_warns = [line for line in warn_lines if "is outside workspace" in line]
            self.assertEqual(len(tracking_warns), 1)
            self.assertEqual(len(workspace_warns), 1)
            self.assertEqual(events.warnings.get("tracking_error"), 1)
            self.assertEqual(events.warnings.get("out_of_workspace"), 1)
        finally:
            bridge.close()


if __name__ == "__main__":
    unittest.main()
