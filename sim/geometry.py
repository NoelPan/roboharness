"""Robot kinematics, camera calibration, and observed container geometry."""

import math

import mujoco
import numpy as np


def arm_indices(model, names):
    joints = [model.joint(name).id for name in names]
    return model.jnt_qposadr[joints], model.jnt_dofadr[joints], joints


def rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, (target @ current.T).ravel())
    if q[0] < 0:
        q *= -1
    sine = np.linalg.norm(q[1:])
    return q[1:] * (2 * np.arctan2(sine, q[0]) / sine) if sine > 1e-10 else 2 * q[1:]


class IKError(RuntimeError):
    def __init__(self, message, position_error_m, rotation_error_rad):
        super().__init__(message)
        self.position_error_m = position_error_m
        self.rotation_error_rad = rotation_error_rad


IK_POSITION_M = 0.0004
IK_ROTATION_RAD = 0.004


def solve_ik(model, initial, target, *, indices, rotation=None, site_id=None, max_steps=400,
             check_abort=None, nearest_within=None):
    """Solve endpoint DLS IK, optionally returning a near pose within (metres, radians)."""
    data = mujoco.MjData(model)
    data.qpos[:] = initial
    qindices, vindices, joints = indices
    if site_id is None:
        site_id = model.site("tcp").id
    desired_rotation = np.diag((1.0, -1.0, -1.0)) if rotation is None else rotation
    target = np.asarray(target)
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    damping = 0.012**2 * np.eye(6)
    nearest = None
    best_score = math.inf
    closest_residual = (math.inf, math.inf, math.inf)
    for step in range(max_steps):
        if check_abort is not None:
            check_abort()
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        ep = target - data.site_xpos[site_id]
        er = rotation_error(desired_rotation, data.site_xmat[site_id].reshape(3, 3))
        distance = float(np.linalg.norm(ep))
        angle = float(np.linalg.norm(er))
        if distance < IK_POSITION_M and angle < IK_ROTATION_RAD:
            return data.qpos.copy(), distance, angle, step
        closest_residual = min(closest_residual, (distance + 0.25 * angle, distance, angle))
        if nearest_within is not None:
            position_limit, rotation_limit = nearest_within
            if distance <= position_limit and angle <= rotation_limit:
                score = distance / position_limit + angle / rotation_limit
                if score < best_score:
                    nearest = data.qpos.copy(), distance, angle, step
                    best_score = score
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        jac = np.vstack((jacp[:, vindices], 0.25 * jacr[:, vindices]))
        error = np.concatenate((ep, 0.25 * er))
        delta = jac.T @ np.linalg.solve(jac @ jac.T + damping, error)
        delta *= min(1.0, 0.08 / max(np.linalg.norm(delta), 1e-12))
        data.qpos[qindices] += delta
        for qi, ji in zip(qindices, joints):
            if model.jnt_limited[ji]:
                data.qpos[qi] = np.clip(data.qpos[qi], *model.jnt_range[ji])
    if nearest is not None:
        return nearest
    _, distance, angle = closest_residual
    raise IKError(f"IK failed for {target}: translation={distance}, rotation={angle}", distance, angle)


def quaternion_matrix(quaternion):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quaternion, dtype=float))
    return matrix.reshape(3, 3)


def euler_matrix(euler_deg):
    """Map [roll, pitch, yaw] in degrees to Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    angles = np.asarray(euler_deg, dtype=float)
    if not np.all(np.isfinite(angles)):
        raise ValueError("Euler angles must be finite numbers")
    roll, pitch, yaw = np.deg2rad(angles)
    cr, cp, cy = np.cos((roll, pitch, yaw))
    sr, sp, sy = np.sin((roll, pitch, yaw))
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def matrix_euler(rotation):
    """Choose canonical [roll, pitch, yaw] degrees, with zero roll at gimbal lock."""
    cp = math.hypot(rotation[0, 0], rotation[1, 0])
    pitch = math.atan2(-rotation[2, 0], cp)
    if cp < 1e-12:
        roll = 0.0
        yaw = math.atan2(-rotation[0, 1], rotation[1, 1])
    else:
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    return np.rad2deg([roll, pitch, yaw])


def axis_rotation(axis, angle):
    x, y, z = axis
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + math.sin(angle) * cross + 2 * math.sin(angle / 2)**2 * (cross @ cross)


def pose(position, rotation):
    return {"position_m": position.tolist(), "euler_deg": matrix_euler(rotation).tolist()}
