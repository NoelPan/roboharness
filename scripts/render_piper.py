"""Render the three native RGB cameras in a dual-arm tabletop scene."""

import argparse
import os
from pathlib import Path
import sys

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
CAMERAS = ("cam_head", "left_wrist", "right_wrist")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("template", "pen", "key", "libero"), default="template")
    parser.add_argument("--robot", choices=("x5", "piper"), default="x5")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/piper")
    parser.add_argument("--renderer", choices=("osmesa", "egl", "glfw"), default="osmesa")
    args = parser.parse_args()
    os.environ["MUJOCO_GL"] = args.renderer

    import mujoco
    sys.path.insert(0, str(ROOT))
    from sim.robots import SCENES, load_scene

    model = load_scene(SCENES[args.scene], args.robot)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, width=640, height=480) as renderer:
        for name in CAMERAS:
            camera = model.camera(name)
            # MuJoCo's renderer stores clipping on the scene, not on each camera.
            model.vis.map.znear, model.vis.map.zfar = camera.user / model.stat.extent
            renderer.update_scene(data, camera=name)
            output = args.output_dir / f"{name}.png"
            Image.fromarray(renderer.render()).save(output)
            print(output)


if __name__ == "__main__":
    main()
