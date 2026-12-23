"""TCP pose planning, sampled collision checks, and bounded feedback control."""

from dataclasses import dataclass, replace
import math

import mujoco
import numpy as np

from .geometry import (IK_POSITION_M, IK_ROTATION_RAD, IKError, axis_rotation, euler_matrix,
                       pose, rotation_error, solve_ik)
from .protocol import MILLIMETER_DECIMALS, POSITION_DECIMALS
from .simulation import ControlFault, JointTrackingError, TaskTimeout, UserStop


STABLE_DURATION_S = 0.20
STABLE_POSITION_M = 0.0004
STABLE_ROTATION_RAD = math.radians(0.20)
NEAR_POSITION_M = 0.02
NEAR_ROTATION_RAD = math.radians(8)
ARRIVE_POSITION_M = 0.01
ARRIVE_ROTATION_DEG = 5
OPEN_FOR_HALF_TURN = 0.9


class MotionError(RuntimeError):
    def __init__(self, message, code="motion_failed", *, arm=None, action_index=None):
        super().__init__(message)
        self.code = code
        self.arm = arm
        self.action_index = action_index
        self.trajectory = None
        self.alternatives = []


def check_workspace(position, low, high, *, phase):
    outside = (position < low) | (position > high)
    if np.any(outside):
        axes = ", ".join(axis for axis, invalid in zip("xyz", outside) if invalid)
        point = ", ".join(f"{coordinate:.{POSITION_DECIMALS}f}" for coordinate in position)
        raise MotionError(f"{phase} TCP ({point}) m is outside workspace ({axes} axis)", "out_of_workspace")


@dataclass
class Trajectory:
    segments: np.ndarray
    duration_s: float
    position: np.ndarray
    rotation: np.ndarray
    path: str
    approximate: bool = False
    half_turn: bool = False


@dataclass
class JawTravel:
    opening: float
    start: float
    end: float
    duration_s: float


def joint_spline(waypoints):
    """Fit cubic Bézier segments with shared tangents and no per-joint overshoot."""
    knots = np.asarray(waypoints)
    secants = np.diff(knots, axis=0)
    tangents = np.zeros_like(knots)
    tangents[0], tangents[-1] = secants[0], secants[-1]
    before, after = secants[:-1], secants[1:]
    # A monotone cubic uses the harmonic mean for slopes of the same sign.
    np.divide(2 * before * after, before + after, out=tangents[1:-1], where=before * after > 0)
    return np.stack((knots[:-1], knots[:-1] + tangents[:-1] / 3,
                     knots[1:] - tangents[1:] / 3, knots[1:]), axis=1)


def sample_segment(points, u):
    v = 1 - u
    position = v**3 * points[0] + 3 * v * u * (v * points[1] + u * points[2]) + u**3 * points[3]
    slopes = 3 * np.diff(points, axis=0)
    derivative = v**2 * slopes[0] + 2 * v * u * slopes[1] + u**2 * slopes[2]
    return position, derivative


class Motion:
    def __init__(self, simulation, arm=None):
        self.sim = simulation
        self.arm = simulation.arms[arm]
        self.settings = simulation.settings
        self.check_data = mujoco.MjData(simulation.model)

    def workspace(self, start, margin=0.0):
        # Allow a trajectory to return from an out-of-bounds initial pose.
        return (np.minimum(self.settings["workspace_min_m"], start) - margin,
                np.maximum(self.settings["workspace_max_m"], start) + margin)

    def plan(self, start_pose, position, rotation, relative=None, *, speed_scale=1.0):
        sim, arm = self.sim, self.arm
        start_pos, start_rot = start_pose
        distance = math.dist(position, start_pos)
        if not math.isfinite(distance / self.settings["cartesian_waypoint_m"]):
            raise MotionError("Target distance exceeds the numerical range for IK planning", "ik_unreachable")
        if relative is None:
            vector = rotation_error(rotation, start_rot)
            angle = np.linalg.norm(vector)
            axis = vector / angle if angle > 1e-10 else np.array([1., 0., 0.])
            angular_travel = angle
        else:
            frame, angles = relative
            angular_travel = math.radians(float(np.sum(np.abs(angles))))

        count = max(1, math.ceil(distance / self.settings["cartesian_waypoint_m"]),
                    math.ceil(angular_travel / math.radians(self.settings["angular_waypoint_deg"])))
        qpos = sim.data.qpos.copy()
        path = [qpos[arm.qi].copy()]
        for index in range(1, count + 1):
            sim.check_abort()
            fraction = index / count
            waypoint = start_pos + fraction * (position - start_pos)
            if relative is None:
                attitude = axis_rotation(axis, fraction * angle) @ start_rot
            else:
                delta = euler_matrix(fraction * angles)
                attitude = start_rot @ delta if frame == "tcp" else delta @ start_rot
            try:
                qpos, *_ = solve_ik(sim.model, qpos, waypoint, rotation=attitude,
                                    indices=(arm.qi, arm.vi, arm.joints), site_id=arm.tcp_site,
                                    check_abort=sim.check_abort)
            except IKError as exc:
                point = ", ".join(f"{coordinate:.{POSITION_DECIMALS}f}" for coordinate in waypoint)
                raise MotionError(
                    f"No IK solution at waypoint ({point}) m; adjust gripper orientation, target, or intermediate waypoint",
                    "ik_unreachable",
                ) from exc
            next_q = qpos[arm.qi].copy()
            if np.max(np.abs(next_q - path[-1])) > 1.8:
                raise MotionError("IK branch discontinuity", "ik_discontinuous")
            path.append(next_q)
        return self.trajectory(path, position, rotation, distance, "line", speed_scale=speed_scale)

    def trajectory(self, waypoints, position, rotation, distance, path, *, speed_scale=1.0):
        check_workspace(position, *self.workspace(self.arm.tcp), phase="Planned endpoint")
        segments = joint_spline(waypoints)
        tcp_derivative = self.check_path(segments)
        count = len(segments)
        # Bézier derivative control points bound each joint along the spline.
        # Convert from segment parameter to normalized full-path progress.
        slopes = 3 * np.diff(segments, axis=1)
        max_slope = count * np.max(np.abs(slopes))
        max_curvature = count**2 * np.max(np.abs(2 * np.diff(slopes, axis=1)))
        # Apply the chain rule to the quintic time scaling at execution.
        # Peak first and second derivatives of that scaling are 1.875 and 5.774.
        base_duration = max(0.3,
                            1.875 * max_slope / self.settings["max_joint_speed_rad_s"],
                            math.sqrt((5.78 * max_slope + 1.875**2 * max_curvature)
                                      / self.settings["max_joint_accel_rad_s2"]),
                            1.875 * max(distance, tcp_derivative) / self.settings["max_tcp_speed_m_s"])
        duration = base_duration / float(speed_scale)
        return Trajectory(segments, duration, position, rotation, path)

    def check_path(self, segments):
        sim, arm, data = self.sim, self.arm, self.check_data
        jacobian = np.empty((3, sim.model.nv))
        max_tcp_derivative = 0.0
        bounds = self.workspace(arm.tcp, IK_POSITION_M)
        for segment in segments:
            joint_derivative = 3 * np.max(np.abs(np.diff(segment, axis=0)))
            samples = max(2, math.ceil(joint_derivative / self.settings["path_sample_joint_rad"]))
            for fraction in np.linspace(0, 1, samples + 1):
                sim.check_abort()
                joints, velocity = sample_segment(segment, fraction)
                data.qpos[:] = sim.data.qpos
                data.qpos[arm.qi] = joints
                mujoco.mj_forward(sim.model, data)
                check_workspace(data.site_xpos[arm.tcp_site], *bounds, phase="Planned path")
                mujoco.mj_jacSite(sim.model, data, jacobian, None, arm.tcp_site)
                tcp_derivative = np.linalg.norm(jacobian[:, arm.vi] @ velocity)
                max_tcp_derivative = max(max_tcp_derivative, tcp_derivative)
        return len(segments) * max_tcp_derivative

    def endpoint_solutions(self, position, rotation, allow_near):
        sim, arm = self.sim, self.arm
        qpos = sim.data.qpos.copy()
        current = qpos[arm.qi].copy()
        low, high = sim.model.jnt_range[arm.joints].T.copy()
        unlimited = ~sim.model.jnt_limited[arm.joints].astype(bool)
        low[unlimited], high[unlimited] = -np.inf, np.inf
        seeds = [current, sim.model.key("home").qpos[arm.qi]]
        for turn in (math.pi, -math.pi):
            wrist = current.copy()
            wrist[-1] += turn
            if low[-1] <= wrist[-1] <= high[-1]:
                seeds.append(wrist)
        seeds.extend(current + np.random.default_rng(0).normal(0, 0.6, (6, len(current))))
        limits = (NEAR_POSITION_M, NEAR_ROTATION_RAD) if allow_near else None
        solutions = []
        misses = []
        tried = []
        for seed in seeds:
            seed = np.clip(seed, low, high)
            if any(np.allclose(seed, previous, atol=1e-5, rtol=0) for previous in tried):
                continue
            tried.append(seed)
            qpos[arm.qi] = seed
            try:
                solved, distance, angle, _ = solve_ik(
                    sim.model, qpos, position, rotation=rotation, indices=(arm.qi, arm.vi, arm.joints),
                    site_id=arm.tcp_site, check_abort=sim.check_abort, nearest_within=limits)
            except IKError as exc:
                misses.append((exc.position_error_m, exc.rotation_error_rad))
                continue
            joints = solved[arm.qi]
            near = distance >= IK_POSITION_M or angle >= IK_ROTATION_RAD
            travel = float(np.sum(np.abs(joints - current)))
            deviation = distance / NEAR_POSITION_M + angle / NEAR_ROTATION_RAD if near else 0.0
            solutions.append((near, deviation, travel, solved))
        return sorted(solutions, key=lambda solution: solution[:3]), misses

    def plan_target(self, start_pose, position, rotation, relative, path, allow_near, verify, *, speed_scale=1.0):
        solutions, misses = self.endpoint_solutions(position, rotation, allow_near)
        if not solutions:
            distance, angle = min(misses, key=lambda miss: miss[0] + 0.25 * miss[1])
            raise MotionError(f"Multi-seed IK found no solution for the endpoint pose (closest offset "
                              f"{distance * 1000:.{MILLIMETER_DECIMALS}f} mm / {math.degrees(angle):.1f} deg)",
                              "ik_unreachable")

        sim, arm = self.sim, self.arm
        line_error = None
        path_error = None
        for near, _, _, solved in solutions:
            goal, attitude = position, rotation
            if near:
                self.check_data.qpos[:] = solved
                mujoco.mj_forward(sim.model, self.check_data)
                tcp = self.check_data.site(arm.tcp_site)
                goal, attitude = tcp.xpos.copy(), tcp.xmat.reshape(3, 3).copy()
            # Exact seeds share one Cartesian line, but may yield different joint paths.
            if path != "joint" and (near or line_error is None):
                try:
                    plan = self.plan(start_pose, goal, attitude, relative, speed_scale=speed_scale)
                    verify(plan)
                    return replace(plan, approximate=near)
                except MotionError as exc:
                    if line_error is None:
                        line_error = exc
            if path == "line":
                continue
            try:
                distance = np.linalg.norm(goal - start_pose[0])
                plan = self.trajectory([sim.data.qpos[arm.qi], solved[arm.qi]], goal, attitude, distance, "joint",
                                       speed_scale=speed_scale)
                verify(plan)
                return replace(plan, approximate=near)
            except MotionError as exc:
                path_error = exc
        if path == "line":
            if line_error.code not in ("ik_unreachable", "ik_discontinuous"):
                raise line_error
            raise MotionError(f"Endpoint IK is solvable, but straight-line path planning failed: {line_error}",
                              "ik_path_unreachable") from line_error
        raise path_error from line_error

    def alternative_poses(self, start_pose, position, rotation, verify):
        """Suggest at most one tilt at the same XYZ and one height at the same attitude."""
        world_up = np.array([0., 0., 1.])
        approach = rotation @ self.arm.approach_axis()
        pitch = math.degrees(math.asin(float(np.clip(-approach @ world_up, -1, 1))))
        tilt_axis = np.cross(approach, world_up)
        magnitude = np.linalg.norm(tilt_axis)
        axes = ([tilt_axis / magnitude] if magnitude > 1e-6 else
                [np.array(v) for v in ((1., 0., 0.), (0., 1., 0.), (-1., 0., 0.), (0., -1., 0.))])
        angles = {pitch - level for level in (60, 45, 30, 0) if pitch - level > 5}
        angles.add(15)
        tilts = ((position, axis_rotation(axis, math.radians(delta)) @ rotation)
                 for delta in sorted(angles) for axis in axes)
        heights = ((position + dz * world_up, rotation) for dz in (-0.03, -0.06, -0.10, 0.03, 0.06))
        suggestions = []
        for candidates in (tilts, heights):
            for target, attitude in candidates:
                try:
                    plan = self.plan(start_pose, target, attitude)
                    verify(plan)
                except MotionError:
                    continue
                suggestions.append({**pose(target, attitude), "path": "line"})
                break
        return suggestions

    def plan_move(self, start_pose, position, rotation, relative, path, allow_near, allow_half_turn,
                  check_combined=False, *, speed_scale=1.0):
        def verify(plan):
            if check_combined:
                preflight_group(self.sim, [(self, plan)])

        attitudes = [rotation]
        if allow_half_turn:
            attitudes.append(rotation @ axis_rotation(self.arm.approach_axis(), math.pi))
        options = []
        error = None
        for index, attitude in enumerate(attitudes):
            try:
                plan = self.plan_target(
                    start_pose, position, attitude, relative, path, allow_near, verify, speed_scale=speed_scale
                )
            except MotionError as exc:
                if error is None or error.code == "ik_unreachable":
                    error = exc
                continue
            travel = np.sum(np.abs(plan.segments[-1, -1] - plan.segments[0, 0]))
            options.append((plan.approximate, travel, replace(plan, half_turn=bool(index))))
        if options:
            return min(options, key=lambda option: option[:2])[2]

        if error.code in ("ik_unreachable", "ik_path_unreachable"):
            verify_suggestion = (lambda plan: preflight_group(self.sim, [(self, plan)])) if self.sim.dual_arm else verify
            error.alternatives = self.alternative_poses(start_pose, position, rotation, verify_suggestion)
        raise error

    def move_pose(self, start_pose, position, rotation, relative=None, path="line",
                  allow_near=False, allow_half_turn=False, *, speed_scale=1.0):
        trajectory = self.plan_move(
            start_pose, position, rotation, relative, path, allow_near, allow_half_turn, speed_scale=speed_scale
        )
        try:
            self.execute(trajectory)
        except (MotionError, ControlFault, TaskTimeout, UserStop, KeyboardInterrupt) as exc:
            exc.trajectory = trajectory
            raise
        return trajectory

    def execute(self, trajectory):
        return execute_group(self.sim, [(self, trajectory)])[0]

    def plan_opening(self, opening):
        arm = self.arm
        if not arm.min_opening_m <= opening <= arm.max_opening_m:
            raise MotionError("Target gripper opening is outside calibrated range", "opening_out_of_range")
        start, end = arm.jaw_reference, arm.jaw_control(opening)
        travel = abs(arm.requested_opening_m - opening)
        return JawTravel(opening, start, end, travel / self.settings["max_opening_speed_m_s"])

    def set_opening(self, opening):
        return execute_group(self.sim, [(self, self.plan_opening(opening))])[0]

    def update_reference(self, plan, fraction, duration):
        arm = self.arm
        if isinstance(plan, JawTravel):
            arm.jaw_reference = plan.start + (plan.end - plan.start) * fraction
        else:
            joints, velocity = trajectory_reference(plan, fraction, duration)
            arm.arm_reference[:] = joints
            arm.arm_velocity[:] = velocity

    def result(self, plan):
        arm = self.arm
        if isinstance(plan, JawTravel):
            measured = arm.jaw_opening()
            if measured - plan.opening > 0.001 and arm.pad_feedback()["status"] != "no_contact":
                return "contact_limited"
            if abs(measured - plan.opening) <= 0.004:
                return "reached_opening"
            return None
        error = np.linalg.norm(arm.tcp - plan.position)
        angle = np.linalg.norm(rotation_error(plan.rotation, arm.tcp_rotation))
        speed = np.max(np.abs(arm.data.qvel[arm.vi]))
        if (error < self.settings["tracking_tolerance_m"]
                and angle < math.radians(self.settings["tracking_tolerance_deg"]) and speed < 0.025):
            return "ok"
        return None


def trajectory_reference(trajectory, fraction, duration):
    segments = trajectory.segments
    count = len(segments)
    progress = count * fraction**3 * (10 + fraction * (-15 + 6 * fraction))
    index = min(int(progress), count - 1)
    joints, derivative = sample_segment(segments[index], progress - index)
    velocity = derivative * (count * 30 * fraction**2 * (1 - fraction)**2 / duration)
    return joints, velocity


def check_group_path(sim, motions, steps, timestep):
    # Sample the exact combined references on one scratch MjData. Closing
    # fingers can stop on a target, so the runtime watchdog still checks contacts.
    data = motions[0][0].check_data
    for tick in range(max(steps) + 1):
        sim.check_abort()
        data.qpos[:] = sim.data.qpos
        for (motion, plan), count in zip(motions, steps):
            arm = motion.arm
            fraction = min(tick / count, 1)
            if isinstance(plan, Trajectory):
                data.qpos[arm.qi], _ = trajectory_reference(plan, fraction, count * timestep)
            else:
                # Model a blocked closure at the contacted object's current
                # opening. Free motion or premature contact is checked live.
                target = plan.start + (plan.end - plan.start) * fraction
                if arm.contact_instance or arm.held:
                    measured = (arm.jaw_opening() - arm.min_opening_m) / 2
                    target = max(min(measured, plan.start), target)
                data.qpos[arm.finger_indices] = target * arm.finger_directions
        mujoco.mj_forward(sim.model, data)
        if collisions := sim.inter_arm_collisions(data):
            pair = " / ".join(collisions[0]["geoms"])
            raise MotionError(f"Planned path would cause dual-arm collision ({pair}); replan the path", "path_collision")


def preflight_group(sim, motions):
    timestep = sim.model.opt.timestep
    steps = [max(1, math.ceil(plan.duration_s / timestep)) for _, plan in motions]
    check_group_path(sim, motions, steps, timestep)


def execute_group(sim, motions):
    """Apply all active arm and jaw references, then advance one physics step."""
    timestep = sim.model.opt.timestep
    steps = [max(1, math.ceil(plan.duration_s / timestep)) for _, plan in motions]
    if sim.dual_arm:
        check_group_path(sim, motions, steps, timestep)
    measured_workspaces = [
        (index, motion.arm, motion.workspace(motion.arm.tcp, motion.settings["tracking_tolerance_m"]))
        for index, (motion, plan) in enumerate(motions) if isinstance(plan, Trajectory)
    ]
    jaw_settle = round(0.45 / timestep)
    stable_steps = math.ceil(STABLE_DURATION_S / timestep)
    settle_timeout = math.ceil(sim.settings["settle_timeout_s"] / timestep)
    trajectory_end = max(steps)
    before = sim.step_count
    for motion, plan in motions:
        if isinstance(plan, JawTravel):
            arm = motion.arm
            measured = arm.jaw_opening()
            arm.jaw_closing = plan.opening < measured
            if plan.opening > arm.requested_opening_m:
                arm.hold_force_requested = False
            elif plan.opening < measured:
                arm.hold_force_requested = True
            if plan.opening > arm.requested_opening_m and plan.opening > measured:
                arm.release_in_progress = measured
            arm.requested_opening_m = plan.opening
    results = [None] * len(motions)
    stable_pose = [None] * len(motions)
    try:
        for tick in range(1, trajectory_end + max(jaw_settle, settle_timeout) + 1):
            sim.check_abort()
            for (motion, plan), count in zip(motions, steps):
                if tick <= count:
                    motion.update_reference(plan, tick / count, count * timestep)
            sim.step()
            if measured_workspaces:
                mujoco.mj_kinematics(sim.model, sim.data)
                for index, arm, bounds in measured_workspaces:
                    try:
                        check_workspace(arm.tcp, *bounds, phase="Measured")
                    except MotionError as exc:
                        exc.arm = arm.name
                        exc.action_index = index
                        raise
            if tick < min(steps):
                continue
            mujoco.mj_forward(sim.model, sim.data)
            for index, ((motion, plan), count) in enumerate(zip(motions, steps)):
                is_grip = isinstance(plan, JawTravel)
                if is_grip:
                    if results[index] is not None or tick < count + jaw_settle:
                        continue
                    results[index] = motion.result(plan)
                    if results[index] is None:
                        raise MotionError(
                            "Gripper did not reach target opening",
                            "opening_tracking_error",
                            arm=motion.arm.name,
                            action_index=index,
                        )
                    continue
                # A simultaneous move or grip can still disturb this TCP.
                if tick < trajectory_end:
                    continue
                results[index] = None
                if motion.result(plan) is None:
                    stable_pose[index] = None
                else:
                    position, rotation = motion.arm.tcp, motion.arm.tcp_rotation
                    reference = stable_pose[index]
                    if (reference is None
                            or np.linalg.norm(position - reference[1]) > STABLE_POSITION_M
                            or np.linalg.norm(rotation_error(rotation, reference[2])) > STABLE_ROTATION_RAD):
                        stable_pose[index] = (tick, position, rotation)
                    elif tick - reference[0] >= stable_steps:
                        results[index] = "ok"
                if results[index] is None and tick >= trajectory_end + settle_timeout:
                    arm = motion.arm
                    error_mm = np.linalg.norm(arm.tcp - plan.position) * 1000
                    angle_deg = math.degrees(np.linalg.norm(rotation_error(plan.rotation, arm.tcp_rotation)))
                    raise MotionError(
                        f"TCP did not reach target and settle within timeout ({arm.name or 'main'}, "
                        f"final error {error_mm:.{MILLIMETER_DECIMALS}f} mm / {angle_deg:.1f} deg)",
                        "tracking_error",
                        arm=arm.name,
                        action_index=index,
                    )
            if all(result is not None for result in results):
                return results
    except JointTrackingError as exc:
        fault_index = next(
            (index for index, arm, _ in measured_workspaces if arm.name == exc.arm_name),
            None,
        )
        if fault_index is not None:
            arm_label = exc.arm_name or "Arm"
            err_deg = math.degrees(exc.error_rad)
            raise MotionError(
                f"{arm_label} joint tracking error exceeded limit ({exc.error_rad:.3f} rad / {err_deg:.1f} deg, possible contact or obstruction); trajectory aborted",
                "tracking_error",
                arm=exc.arm_name,
                action_index=fault_index,
            ) from exc
        raise
    finally:
        for motion, plan in motions:
            if isinstance(plan, JawTravel):
                arm = motion.arm
                arm.jaw_closing = False
                arm.release_in_progress = None
                if sim.step_count == before:
                    arm.jaw_reference = plan.start
                fraction = (arm.jaw_reference - arm.close_control) / (arm.open_control - arm.close_control)
                arm.requested_opening_m = (plan.opening if arm.jaw_reference == plan.end else
                                           arm.min_opening_m + (arm.max_opening_m - arm.min_opening_m) * fraction)
