"""Task-stable scene instances and snapshot-based geometry."""

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from .geometry import pose


@dataclass(frozen=True)
class Instance:
    id: str
    body: int
    geoms: frozenset
    kind: str
    free_address: int | None
    floor: int
    walls: tuple


def register_instances(model):
    instances = {}
    for body in range(1, model.nbody):
        name = model.body(body).name
        if name == "cube" or name.startswith("cube_"):
            kind = "box"
        elif name.startswith("pen_"):
            kind = "cylinder"
        elif name in ("key", "lock"):
            kind = name
        elif name.startswith("scanned_") or (name.startswith("libero_") and model.body_parentid[body] == 0):
            kind = "mesh"
        elif name == "box" or name.startswith("bin_"):
            kind = "container"
        else:
            continue
        bodies = {body}
        if name.startswith("libero_"):
            # Attached fixtures can contain several rigid and articulated parts.
            for child in range(body + 1, model.nbody):
                if model.body_parentid[child] in bodies:
                    bodies.add(child)
        geoms = frozenset(np.flatnonzero(np.isin(model.geom_bodyid, list(bodies))).tolist())
        joint = model.body_jntadr[body]
        free = (int(model.jnt_qposadr[joint]) if model.body_jntnum[body] == 1
                and model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE
                and model.body_parentid[body] == 0 else None)
        floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name + "_floor")
        walls = tuple(g for g in sorted(geoms) if model.geom(g).name.startswith(name + "_wall_"))
        key = f"obj-{len(instances) + 1}"
        instances[key] = Instance(key, body, geoms, kind, free, floor, walls)
    return instances


def instance_geometry(model, data, instance):
    if instance.kind in ("box", "cylinder"):
        if len(instance.geoms) != 1:
            return None
        geom = next(iter(instance.geoms))
        cylinder = instance.kind == "cylinder"
        shape = mujoco.mjtGeom.mjGEOM_CYLINDER if cylinder else mujoco.mjtGeom.mjGEOM_BOX
        if model.geom_type[geom] != shape:
            return None
        position = data.geom_xpos[geom]
        rotation = data.geom_xmat[geom].reshape(3, 3)
        size = model.geom_size[geom]
        local_size = [2 * size[0], 2 * size[0], 2 * size[1]] if cylinder else (2 * size).tolist()
        return {"reference": "geometry_center", **pose(position, rotation),
                "size_local_m": local_size}

    if instance.kind != "container":
        return None
    floor, walls = instance.floor, instance.walls
    if floor < 0 or not walls or any(model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX for g in walls):
        return None
    floor_type = model.geom_type[floor]
    circle = floor_type == mujoco.mjtGeom.mjGEOM_CYLINDER
    if not circle and floor_type != mujoco.mjtGeom.mjGEOM_BOX:
        return None
    rotation = data.geom_xmat[floor].reshape(3, 3)
    center = data.geom_xpos[floor] + rotation[:, 2] * model.geom_size[floor, 1 if circle else 2]
    wall_rotations = data.geom_xmat[list(walls)].reshape(-1, 3, 3)
    if not np.allclose(wall_rotations[:, :, 2], rotation[:, 2], atol=1e-6):
        return None
    offsets = (data.geom_xpos[list(walls)] - center) @ rotation
    half = model.geom_size[list(walls)]
    # The rim is the upper face of each wall in the container's frame.
    rim = max(data.geom_xpos[list(walls), 2] + wall_rotations[:, 2, 2] * half[:, 2]
              + np.sum(np.abs(wall_rotations[:, 2, :2]) * half[:, :2], axis=1))
    geometry = {"reference": "inner_floor_center", **pose(center, rotation), "rim_z_m": float(rim)}
    if circle:
        directions = wall_rotations[:, :, 0] @ rotation
        faces = np.einsum("ij,ij->i", offsets, directions)
        distances = np.abs(faces) - half[:, 0]
        if len(walls) < 8 or np.any(distances <= 0) or np.ptp(distances) > 0.001:
            return None
        geometry["inner_diameter_m"] = 2 * float(min(distances))
    else:
        extents = np.einsum("gij,gj->gi", np.abs(rotation.T @ wall_rotations), half)
        sides = np.argmax(np.abs(offsets[:, :2]), axis=1)
        negative, positive = [], []
        for axis in (0, 1):
            low = (sides == axis) & (offsets[:, axis] < 0)
            high = (sides == axis) & (offsets[:, axis] > 0)
            if not low.any() or not high.any():
                return None
            negative.append(max(offsets[low, axis] + extents[low, axis]))
            positive.append(min(offsets[high, axis] - extents[high, axis]))
        span = np.asarray(positive) - negative
        if np.any(span <= 0):
            return None
        center = center + rotation[:, :2] @ ((np.asarray(positive) + negative) / 2)
        geometry.update(position_m=center.tolist(), inner_size_local_m=span.tolist())
    return geometry


def instance_pose(data, instance):
    return pose(data.xpos[instance.body], data.xmat[instance.body].reshape(3, 3))


def point_cloud_geometry(points):
    if len(points) < 3:
        return None
    mean = points.mean(axis=0)
    centered = points - mean
    eigenvalues, vectors = np.linalg.eigh(centered.T @ centered)
    if eigenvalues[-2] <= eigenvalues[-1] * 1e-10:
        return None
    axes = vectors[:, ::-1].copy()
    # Give the first two unoriented PCA axes a deterministic sign.
    for index in (0, 1):
        axis = axes[:, index]
        if axis[np.argmax(np.abs(axis))] < 0:
            axis *= -1
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    projected = centered @ axes
    low, high = projected.min(axis=0), projected.max(axis=0)
    center = mean + axes @ ((low + high) / 2)
    return {"reference": "visible_bbox_center", **pose(center, axes),
            "size_local_m": (high - low).tolist()}


def sample_geometry_error(geometry, amplitude, rng):
    """Sample the reported coordinates and lengths for one snapshot instance."""
    offsets = [amplitude * rng.uniform(-1.0, 1.0) for _ in range(3)]
    estimate = {"position_m": tuple(value + offset for value, offset in zip(geometry["position_m"], offsets))}

    def noisy_length(value):
        return max(math.ulp(value), value + amplitude * rng.uniform(-1.0, 1.0))

    estimate["size_local_m"] = tuple(noisy_length(value) for value in geometry["size_local_m"])
    return estimate


def resolve(selection, snapshot, camera):
    visible = snapshot.views[camera].visible
    geometry = snapshot.geometry[camera]
    ids = [key for match in selection["matches"] for key in match["ids"]]
    if any(key not in visible for key in ids):
        raise ValueError("Locator returned an instance ID that is not visible or does not exist in the selected camera")
    status = selection["status"]
    unresolved = selection["unresolved"]
    if (bool(ids) != (status != "not_found")
            or (status == "found" and unresolved)
            or (status == "partial" and not unresolved)
            or (status == "ambiguous" and not any(len(m["ids"]) > 1 for m in selection["matches"]))):
        raise ValueError("Locator status, matches, and unresolved fields are inconsistent")
    unsupported = sorted({key for key in ids if geometry[key] is None})
    if unsupported:
        return {"status": "error", "code": "insufficient_visible_points", "instance_ids": unsupported,
                "camera": camera, "sim_time_s": snapshot.sim_time_s,
                "message": "Insufficient visible points in the selected camera to estimate object geometry"}
    objects = [{"id": key, "match": match["description"], **geometry[key]}
               for match in selection["matches"] for key in match["ids"]]
    return {"status": status, "camera": camera, "sim_time_s": snapshot.sim_time_s,
            "frame": "world", "units": "m", "coordinate_source": "visible_point_cloud",
            "objects": objects, "unresolved": unresolved}
