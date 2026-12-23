"""Open the display gallery or the native-scale LIBERO physics scene."""

import argparse
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true", help="Open an interactive MuJoCo viewer")
    parser.add_argument("--physics", action="store_true", help="Use native sizes, gravity and movable objects/drawers")
    args = parser.parse_args()
    os.environ["MUJOCO_GL"] = "glfw"
    import mujoco
    import mujoco.viewer
    scene = ROOT / "sim/scenes/libero" / ("physics.xml" if args.physics else "gallery.xml")
    if not scene.exists():
        parser.error("先运行 python scripts/audit_libero_physics.py 生成原尺寸物理场景")
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0, 0, .85 if args.physics else .9]
        viewer.cam.distance = 5.0 if args.physics else 15.5
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -53
        while viewer.is_running():
            start = time.monotonic()
            if args.physics:
                mujoco.mj_step(model, data, nstep=max(1, round(.02 / model.opt.timestep)))
            viewer.sync()
            time.sleep(max(0, (.02 if args.physics else .03) - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
