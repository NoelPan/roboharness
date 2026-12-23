"""Capture RGB, visible instances and transforms between physics steps."""

import io
import math
from dataclasses import dataclass
from types import MappingProxyType

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .localization import instance_pose, point_cloud_geometry


def jpeg(image):
    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=92)
        return buffer.getvalue()


def instance_pixels(segmentation, instances):
    geom_pixels = segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    pixels = {}
    for key, instance in instances.items():
        ys, xs = np.where(geom_pixels & np.isin(segmentation[:, :, 0], list(instance.geoms)))
        if len(xs):
            pixels[key] = (ys, xs)
    return pixels


@dataclass(frozen=True)
class CameraProjection:
    pos: np.ndarray
    forward: np.ndarray
    up: np.ndarray
    frustum_top: float
    frustum_bottom: float
    frustum_center: float
    frustum_width: float
    frustum_near: float
    frustum_far: float
    orthographic: bool

    @classmethod
    def from_mjv(cls, cam) -> "CameraProjection":
        return cls(
            pos=np.asarray(cam.pos, dtype=float).copy(),
            forward=np.asarray(cam.forward, dtype=float).copy(),
            up=np.asarray(cam.up, dtype=float).copy(),
            frustum_top=float(cam.frustum_top),
            frustum_bottom=float(cam.frustum_bottom),
            frustum_center=float(cam.frustum_center),
            frustum_width=float(cam.frustum_width),
            frustum_near=float(cam.frustum_near),
            frustum_far=float(cam.frustum_far),
            orthographic=bool(cam.orthographic),
        )


def _back_project_coords(xs, ys, distances, width, height, camera):
    frustum_height = camera.frustum_top - camera.frustum_bottom
    halfwidth = camera.frustum_width or 0.5 * width / height * frustum_height
    horizontal = camera.frustum_center + (2 * (xs + 0.5) / width - 1) * halfwidth
    vertical = camera.frustum_top - (ys + 0.5) / height * frustum_height
    if not camera.orthographic:
        scale = distances / camera.frustum_near
        horizontal *= scale
        vertical *= scale
    right = np.cross(camera.forward, camera.up)
    return (camera.pos + horizontal[:, None] * right + vertical[:, None] * camera.up
            + distances[:, None] * camera.forward)


def back_project(depth, pixels, camera):
    ys, xs = pixels
    distances = depth[ys, xs]
    valid = np.isfinite(distances) & (distances > 0)
    ys, xs, distances = ys[valid], xs[valid], distances[valid]
    height, width = depth.shape
    return _back_project_coords(xs, ys, distances, width, height, camera)


def _estimate_surface_normal(depth, projection, px, py, center_world, center_depth, max_depth):
    height, width = depth.shape
    radius = 2
    y0, y1 = max(0, py - radius), min(height, py + radius + 1)
    x0, x1 = max(0, px - radius), min(width, px + radius + 1)
    ys_grid, xs_grid = np.mgrid[y0:y1, x0:x1]
    ys = ys_grid.ravel()
    xs = xs_grid.ravel()
    ds = depth[ys, xs]
    max_jump = max(0.015, 0.03 * center_depth)
    valid = np.isfinite(ds) & (ds > 0.0) & (ds < max_depth) & (np.abs(ds - center_depth) <= max_jump)
    if int(np.count_nonzero(valid)) < 3:
        return None
    pts = _back_project_coords(xs[valid].astype(float), ys[valid].astype(float), ds[valid].astype(float), width, height, projection)
    centered = pts - pts.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered)
    if eigenvalues[1] <= 1e-10:
        return None
    normal = eigenvectors[:, 0].copy()
    norm = float(np.linalg.norm(normal))
    if norm <= 1e-9:
        return None
    normal /= norm
    if float(np.dot(normal, projection.pos - center_world)) < 0.0:
        normal = -normal
    return normal.tolist()


def measure_normalized_point(depth, projection, x_norm, y_norm):
    height, width = depth.shape
    px = min(max(int(round(x_norm * (width - 1))), 0), width - 1)
    py = min(max(int(round(y_norm * (height - 1))), 0), height - 1)
    max_depth = projection.frustum_far * 0.999 if getattr(projection, "frustum_far", 0) > 0 else float("inf")

    def valid(val):
        return bool(np.isfinite(val) and 0.0 < val < max_depth)

    distance = float(depth[py, px])
    if not valid(distance):
        patch = depth[max(0, py - 1):min(height, py + 2), max(0, px - 1):min(width, px + 2)]
        good = patch[np.isfinite(patch) & (patch > 0) & (patch < max_depth)]
        if good.size == 0:
            return (px, py), None
        distance = float(np.median(good))
    world = _back_project_coords(
        np.asarray([px], dtype=float),
        np.asarray([py], dtype=float),
        np.asarray([distance], dtype=float),
        width,
        height,
        projection,
    )[0]
    normal = _estimate_surface_normal(depth, projection, px, py, world, distance, max_depth)
    return (px, py), (world.tolist(), distance, normal)


def measure_vector_3d(point1_m, point2_m):
    """Compute 3D displacement, length, unit direction, and (yaw_deg, elevation_deg) for point1 -> point2."""
    p1 = np.asarray(point1_m, dtype=float)
    p2 = np.asarray(point2_m, dtype=float)
    delta = p2 - p1
    length_m = float(np.linalg.norm(delta))
    if not math.isfinite(length_m) or length_m <= 1e-6:
        return {
            "status": "degenerate",
            "delta_m": [0.0, 0.0, 0.0],
            "length_m": 0.0,
        }
    direction = delta / length_m
    dx, dy, dz = float(delta[0]), float(delta[1]), float(delta[2])
    yaw_deg = math.degrees(math.atan2(dy, dx))
    elevation_deg = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    return {
        "status": "ok",
        "delta_m": delta.tolist(),
        "length_m": length_m,
        "direction_world": direction.tolist(),
        "yaw_deg": yaw_deg,
        "elevation_deg": elevation_deg,
    }


_POINT_MARKER_COLORS = (
    "#ff3b30",
    "#00e5ff",
    "#ffd60a",
    "#34c759",
    "#ff2d55",
    "#af52de",
    "#5ac8fa",
    "#a8ff00",
)


def _draw_vector_2d(draw, x1, y1, x2, y2, color):
    draw.line((x1, y1, x2, y2), fill="white", width=4)
    draw.line((x1, y1, x2, y2), fill=color, width=2)
    draw.ellipse((x1 - 4, y1 - 4, x1 + 4, y1 + 4), fill=color, outline="white", width=1)
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist >= 3.0:
        ux, uy = dx / dist, dy / dist
        head_len = min(11.0, max(6.0, dist * 0.35))
        head_half_w = head_len * 0.45
        bx, by = x2 - ux * head_len, y2 - uy * head_len
        px, py = -uy * head_half_w, ux * head_half_w
        tip = (int(round(x2)), int(round(y2)))
        left = (int(round(bx + px)), int(round(by + py)))
        right = (int(round(bx - px)), int(round(by - py)))
        draw.polygon((tip, left, right), fill=color, outline="white")
    else:
        draw.ellipse((x2 - 4, y2 - 4, x2 + 4, y2 + 4), fill=color, outline="white", width=1)


def _place_marker_label(draw, image, occupied, anchor_x, anchor_y, text, color):
    short = text[:20]
    box_w = max(24, len(short) * 7 + 8)
    label_x = min(max(anchor_x, 1), max(1, image.width - box_w - 2))
    label_y = min(max(anchor_y, 1), max(1, image.height - 17))
    for offset in range(0, image.height, 17):
        candidate = (label_y + offset) % max(1, image.height - 16)
        if all(abs(candidate - ly) >= 16 or abs(label_x - lx) >= box_w + 2 for lx, ly in occupied):
            label_y = candidate
            break
    occupied.append((label_x, label_y))
    draw.rectangle((label_x, label_y, label_x + box_w, label_y + 15), fill="black", outline=color)
    draw.text((label_x + 4, label_y + 2), short, fill="white")


def mark_points(rgb_jpeg, markers=(), vector_markers=None):
    with Image.open(io.BytesIO(rgb_jpeg)) as opened:
        image = opened.convert("RGB")
    draw = ImageDraw.Draw(image)
    occupied = []
    for idx, (px, py, tag, ok) in enumerate(markers):
        color = _POINT_MARKER_COLORS[idx % len(_POINT_MARKER_COLORS)] if ok else "#ff9500"
        radius = 6
        draw.line((px - radius - 1, py, px + radius + 1, py), fill="white", width=3)
        draw.line((px, py - radius - 1, px, py + radius + 1), fill="white", width=3)
        draw.line((px - radius, py, px + radius, py), fill=color, width=1)
        draw.line((px, py - radius, px, py + radius), fill=color, width=1)
        draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=color, outline="white")
        _place_marker_label(draw, image, occupied, px + 10, py - 18, tag, color)
    color_offset = len(markers)
    for idx, (px1, py1, px2, py2, tag, ok) in enumerate(vector_markers or ()):
        color = _POINT_MARKER_COLORS[(color_offset + idx) % len(_POINT_MARKER_COLORS)] if ok else "#ff9500"
        _draw_vector_2d(draw, px1, py1, px2, py2, color)
        mid_x = int(round((px1 + px2) / 2))
        mid_y = int(round((py1 + py2) / 2))
        _place_marker_label(draw, image, occupied, mid_x + 8, mid_y - 18, tag, color)
    return jpeg(image)


def mark_instances(rgb, pixels):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    occupied = []
    for key, (ys, xs) in pixels.items():
        index = np.argmin((xs - np.median(xs)) ** 2 + (ys - np.median(ys)) ** 2)
        x, y = int(xs[index]), int(ys[index])
        label_x = min(max(x + 18, 1), image.width - 43)
        label_y = min(max(y - 23, 1), image.height - 17)
        for offset in range(0, image.height, 17):
            candidate = (label_y + offset) % (image.height - 16)
            if all(abs(candidate - ly) >= 16 or abs(label_x - lx) >= 42 for lx, ly in occupied):
                label_y = candidate
                break
        occupied.append((label_x, label_y))
        draw.line((x, y, label_x + 5, label_y + 8), fill="white", width=2)
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="white")
        draw.rectangle((label_x, label_y, label_x + 40, label_y + 15), fill="black", outline="white")
        draw.text((label_x + 3, label_y + 1), key, fill="white")
    return jpeg(image)


def freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(freeze(item) for item in value)
    return value


def unpack(value):
    if isinstance(value, MappingProxyType):
        return {key: unpack(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [unpack(item) for item in value]
    return value


@dataclass(frozen=True)
class View:
    rgb: bytes
    annotated: bytes
    visible: tuple
    depth: np.ndarray | None = None
    projection: CameraProjection | None = None


@dataclass(frozen=True)
class Snapshot:
    id: str
    sim_time_s: float
    views: MappingProxyType
    geometry: MappingProxyType
    instance_poses: MappingProxyType
    state: MappingProxyType
    action_version: int

    @property
    def visible_ids(self):
        return {key for frame in self.views.values() for key in frame.visible}


class Observer:
    def __init__(self, simulation, settings):
        self.sim = simulation
        self.settings = settings
        self.renderer = None

    def _prepare_frame(self):
        sim = self.sim
        sim.assert_owner()
        sim.check_abort()
        if self.renderer is None:
            self.renderer = mujoco.Renderer(sim.model, height=self.settings["height"], width=self.settings["width"])
        # mj_step integrates qpos after computing its derived transforms.
        mujoco.mj_forward(sim.model, sim.data)

    def capture_rgb(self, camera):
        self._prepare_frame()
        self.renderer.update_scene(self.sim.data, camera=camera)
        return jpeg(Image.fromarray(self.renderer.render()))

    def capture(self, snapshot_id, action_version):
        self._prepare_frame()
        sim = self.sim
        poses = {key: instance_pose(sim.data, item) for key, item in sim.instances.items()}
        views = {}
        geometry = {}
        for camera in sim.cameras:
            sim.check_abort()
            self.renderer.update_scene(sim.data, camera=camera)
            rgb = self.renderer.render()
            self.renderer.enable_segmentation_rendering()
            try:
                segmentation = self.renderer.render()
            finally:
                self.renderer.disable_segmentation_rendering()
            pixels = instance_pixels(segmentation, sim.instances)
            self.renderer.enable_depth_rendering()
            try:
                depth = self.renderer.render().copy()
            finally:
                self.renderer.disable_depth_rendering()
            projection = CameraProjection.from_mjv(mujoco.mjv_averageCamera(*self.renderer.scene.camera))
            estimates = {}
            for key, coordinates in pixels.items():
                estimates[key] = point_cloud_geometry(back_project(depth, coordinates, projection))
            geometry[camera] = estimates
            views[camera] = View(
                jpeg(Image.fromarray(rgb)),
                mark_instances(rgb, pixels),
                tuple(pixels),
                depth=depth,
                projection=projection,
            )
        return Snapshot(snapshot_id, float(sim.data.time), freeze(views), freeze(geometry),
                        freeze(poses), freeze(sim.read_state()), action_version)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
