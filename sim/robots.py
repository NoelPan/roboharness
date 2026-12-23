"""Compose the tabletop scene with a vendored Menagerie robot at startup."""

from pathlib import Path
import xml.etree.ElementTree as ET

ROBOTS = ("x5", "piper")
SCENES_DIR = Path(__file__).resolve().parent / "scenes"
SCENES = {
    "template": SCENES_DIR / "template.xml",
    "pen": SCENES_DIR / "pen/pen.xml",
    "key": SCENES_DIR / "key/key.xml",
    "libero": SCENES_DIR / "libero/libero.xml",
    "pantry": SCENES_DIR / "pantry/pantry.xml",
    "dishrack": SCENES_DIR / "dishrack/dishrack.xml",
    "pour": SCENES_DIR / "pour/pour.xml",
}
MODELS = SCENES_DIR / "models"
TABLETOP_TEMPLATE = SCENES["template"]
TABLETOP_BASE = SCENES_DIR / "tabletop.xml"


def _tabletop_asset_source(scene, root):
    if scene == TABLETOP_TEMPLATE:
        return scene
    for include in root.findall("include[@file]"):
        path = (scene.parent / include.get("file")).resolve()
        if path == TABLETOP_TEMPLATE:
            return path
        if path == TABLETOP_BASE:
            return scene
    return None


def _tabletop_assets(scene, root, source, robot):
    entry = root if source == scene else ET.parse(source).getroot()
    model = entry.find("asset/model[@name='arm']")
    if model is None:
        raise ValueError("引用 tabletop.xml 的场景必须声明名为 arm 的机械臂模型")
    model_file = "agilex_piper/piper.xml" if robot == "piper" else "arx_x5/x5.xml"
    # MuJoCo resolves attached model paths relative to the entry XML.
    model.set("file", str(MODELS / model_file))
    assets = {str(source): ET.tostring(entry, encoding="utf-8")}
    if robot == "piper":
        tabletop = ET.parse(TABLETOP_BASE).getroot()
        # VFS serialization can resolve nested includes against the entry scene
        # instead of tabletop.xml, especially for scenes outside sim/scenes.
        for include in tabletop.findall("include[@file]"):
            include.set("file", str((TABLETOP_BASE.parent / include.get("file")).resolve()))
        key = tabletop.find("keyframe/key[@name='home']")
        key.set("qpos", "-0.14 1.25 -0.95 0 0.30 0 0.03 -0.03  0.14 1.25 -0.95 0 0.30 0 0.03 -0.03")
        key.set("ctrl", "-0.14 1.25 -0.95 0 0.30 0 0.03  0.14 1.25 -0.95 0 0.30 0 0.03")
        assets[str(TABLETOP_BASE)] = ET.tostring(tabletop, encoding="utf-8")
    return assets


def load_scene(scene, robot):
    import mujoco

    path = Path(scene).resolve()
    if robot is not None and robot not in ROBOTS:
        raise ValueError(f"未知机械臂：{robot}")
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"场景 XML 格式无效（{path}）· {exc}") from exc
    asset_source = _tabletop_asset_source(path, root)
    if robot is None and asset_source in (None, path):
        return mujoco.MjModel.from_xml_path(str(path))
    if asset_source is None:
        raise ValueError(f"--robot {robot} 需要 template 或直接引用桌面模板的场景")
    assets = _tabletop_assets(path, root, asset_source, robot or "x5")
    return mujoco.MjModel.from_xml_path(str(path), assets)
