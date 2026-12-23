"""Apply editable estimated LIBERO masses and scale the corresponding inertias."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "sim/scenes/models/libero"


def vector(values):
    return " ".join(f"{float(value):.15g}" for value in values)


def apply_profile(profile_path=ASSETS / "mass_profile.json"):
    profile = json.loads(Path(profile_path).read_text())
    manifest_path = ASSETS / "manifest.json"
    catalog_path = ROOT / "sim/scenes/libero/gallery.catalog.json"
    manifest = json.loads(manifest_path.read_text())
    catalog = json.loads(catalog_path.read_text())
    sources = {row["number"]: row for row in catalog["models"]}
    entries = {row["source_xml"]: row for row in manifest["models"]}
    updates = []
    for estimate in profile["models"]:
        target = estimate["mass_kg"]
        if isinstance(target, bool) or not isinstance(target, (int, float)) or not math.isfinite(target) or target <= 0:
            raise ValueError("Estimated mass must be finite and positive")
        number = estimate["number"]
        entry = entries[sources[number]["source_xml"]]
        attachment = entry["attachment"]
        path = ASSETS / attachment["xml"]
        model = mujoco.MjModel.from_xml_path(str(path))
        body = model.body("object").id
        if model.nbody != 2 or model.body_mass[body] <= 0:
            raise ValueError(f"#{number}: mass profile supports a single rigid object body")
        mass = float(model.body_mass[body])
        original_mass = attachment.get("upstream_mass_kg", mass)
        factor = target / mass
        root = ET.parse(path).getroot()
        node = root.find("worldbody/body[@name='object']")
        old = node.find("inertial")
        if old is not None:
            node.remove(old)
        inertia = ET.Element("inertial", mass=f"{target:.15g}", pos=vector(model.body_ipos[body]),
                             quat=vector(model.body_iquat[body]), diaginertia=vector(model.body_inertia[body] * factor))
        node.insert(1 if node.find("joint") is not None else 0, inertia)
        # Verify in memory with absolute asset paths before mutating any model.
        check = copy.deepcopy(root)
        for asset in check.findall("asset/*[@file]"):
            asset.set("file", str((path.parent / asset.get("file")).resolve()))
        compiled = mujoco.MjModel.from_xml_string(ET.tostring(check, encoding="unicode"))
        np.testing.assert_allclose(compiled.body_mass[body], target, atol=1e-12, rtol=0)
        np.testing.assert_allclose(compiled.body_ipos[body], model.body_ipos[body], atol=1e-12, rtol=0)
        np.testing.assert_allclose(compiled.body_inertia[body], model.body_inertia[body] * factor, rtol=1e-11)
        np.testing.assert_array_equal(compiled.geom_size, model.geom_size)
        updates.append((number, root, path, attachment, original_mass, target, estimate["reason"]))
    for number, root, path, attachment, original_mass, target, reason in updates:
        ET.indent(root)
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
        attachment.update(mass_kg=float(target), upstream_mass_kg=original_mass,
                          mass_origin="local intuitive estimate", mass_profile="mass_profile.json", mass_reason=reason)
        sources[number]["attachment"] = copy.deepcopy(attachment)
        print(f"{number:02d}: {original_mass * 1000:.2f} -> {target * 1000:.0f} g", flush=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n")
    return [{"number": number, "before_kg": original_mass, "after_kg": target, "reason": reason}
            for number, _, _, _, original_mass, target, reason in updates]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=ASSETS / "mass_profile.json")
    args = parser.parse_args()
    apply_profile(args.profile)


if __name__ == "__main__":
    main()
