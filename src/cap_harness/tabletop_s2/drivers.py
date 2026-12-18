"""10-DoF motion drivers for the S2 fixed-base tabletop benchmark (verified in the gate).

Promoted verbatim from ``examples/tabletop_s2/fixed_robot_gate.py`` once the held-transit
gate passed (grasp -> 105 mm lift -> 25.7 deg in-grip rotation -> clearance above the
rotary pins):

* ``solve_10dof``      -- mink 10-DoF IK with the torso-sum active-set projection;
* ``move_line_10dof``  -- Cartesian line at 4 mm spacing (optionally clearance-checked);
* ``transit``          -- collision-aware 10-DoF RRT between Cartesian targets;
* ``grasp`` / ``lift`` / ``place`` / ``insert`` -- the documented skill stages.

The scripted gate keeps only orchestration and diagnostics; these drivers are
benchmark-side embodiment code living with the harness package. A ``trace`` object
(anything with ``stage`` / ``target`` attributes and ``sample`` / ``tick`` methods)
may be attached for gate-side evidence collection.
"""

from __future__ import annotations
import math
import time

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from cap_harness.tabletop_s2.adapter import TORSO_PITCH_MAX_RAD, TabletopS2Adapter
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.tabletop_s2.codec import LEFT_JOINT_NAMES
from cap_harness.tabletop_s2.kinematics import (
    DEFAULT_POSITION_TOL_M, DEFAULT_ROTATION_TOL_RAD, LIFTER_COMMAND_LIMIT_RAD, LIFTER_JOINT_NAMES,
)
from cap_harness.tabletop_s2.transit_planner import (
    PLANNING_TIMEOUT_S, PlanningDeadlineExceeded, TransitPlanner,
)

PITCH_PROBES_DEG = (18.0, 22.0, 25.0, 32.0, 0.0, -22.0)
SLIDE_CANDIDATES_MM = ((35, 45), (45, 55), (25, 40), (15, 30))
TCP_PAST_CENTRE_M = 0.045
CART_STEP_M = 0.004
MAX_JOINT_JUMP_RAD = 0.10
LIFT_TARGET_M = 0.105


def frame(item) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = item.xmat.reshape(3, 3)
    T[:3, 3] = item.xpos
    return T


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def disk_pose(adapter: TabletopS2Adapter) -> np.ndarray:
    return frame(adapter.native_env.data.body("workpiece"))


def tcp_pose(adapter: TabletopS2Adapter) -> np.ndarray:
    return frame(adapter.native_env.data.site("pneumatic_grasp_tcp"))


def held(adapter: TabletopS2Adapter) -> bool:
    return bool(adapter.native_env.world.held_state())


def grasp_targets(disk: np.ndarray, feed_deg: float, pitch_deg: float, d_horiz_mm: float,
                  up_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """(start pose, grasp pose) for one slide_back_down candidate, in the base frame.

    ``feed_deg`` is the workpiece-frame feed azimuth (the documented sector is
    [-23.12, +16.88] U [156.88, 196.88]); the base-frame feed is the live body x clock
    plus this angle (the casting's body quaternion, not the layout yaw).
    """
    up = np.array([0.0, 0.0, 1.0])
    rotation = np.asarray(disk[:3, :3], float)
    body_clock = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])) % 360.0
    feed = np.radians((body_clock + float(feed_deg)) % 360.0)
    # a is the bearing from the casting toward the robot; the tool feeds along the
    # opposite direction (robot -> casting), starting beyond the casting, up.
    horiz = -np.array([math.cos(feed), math.sin(feed), 0.0])
    pitch = np.radians(pitch_deg)
    z = unit(math.cos(pitch) * horiz - math.sin(pitch) * up)  # gripper -> TCP (down/back)
    y = unit(up - z * np.dot(up, z))
    x = np.cross(y, z)
    grasp = np.eye(4)
    grasp[:3, :3] = np.column_stack([x, y, z])
    grasp[:3, 3] = np.asarray(disk[:3, 3], float) + z * TCP_PAST_CENTRE_M
    start = grasp.copy()
    start[:3, 3] = (grasp[:3, 3] + horiz * (1e-3 * d_horiz_mm) + up * (1e-3 * up_mm))
    return start, grasp


class FixedRobotDrivers:
    """The verified 10-DoF drivers over one adapter instance."""

    def __init__(self, adapter: TabletopS2Adapter) -> None:
        self.ad = adapter
        self.planner = TransitPlanner(adapter.native_env.model)
        self.trace: Any = None
        self.public_qpos: np.ndarray | None = None
        self.max_steps: int | None = None
        self.planning_timeout_s: float = PLANNING_TIMEOUT_S
        self.prefer_coupled_transfer: bool = False
        self.transit_seed = None
        self.retry_goal_collision = True
        self.execution = None
        self.failure: ApiError | None = None

    def _fail(self, code: ErrorCode, reason: str, message: str) -> bool:
        self.failure = ApiError(code, message, details={"reason": reason})
        return False

    def qpos(self) -> np.ndarray:
        if self.public_qpos is not None:
            return self.public_qpos.copy()
        return self.ad.native_env.data.qpos.copy()

    def current_tcp(self) -> np.ndarray:
        if self.public_qpos is not None:
            return self.ad._kinematics.tcp_pose(self.public_qpos)
        return tcp_pose(self.ad)

    def execute(self, waypoints) -> bool:
        if self.max_steps is not None and len(waypoints) > self.max_steps:
            return self._fail(ErrorCode.PLANNING_FAILED, "step_budget_exceeded",
                              "collision-checked trajectory exceeds the motion step budget")
        self.execution = self.ad.execute_synchronized(
            np.asarray(waypoints), on_tick=self.trace.tick if self.trace else None,
            max_steps=self.max_steps,
        )
        return bool(self.execution.ok)

    def current_joints(self) -> np.ndarray:
        return np.asarray(self.ad.get_robot_state().joint_positions["primary"], dtype=np.float64)

    def current_lifter(self) -> np.ndarray:
        plant = self.ad.native_env
        qpos = self.qpos()
        return np.array([qpos[plant.model.joint(n).qposadr[0]] for n in LIFTER_JOINT_NAMES])

    def solve_10dof(self, T_base: np.ndarray, seed: np.ndarray | None = None,
                    *, free_lifter: bool = True, strict: bool = False) -> np.ndarray | None:
        plant = self.ad.native_env
        seed_qpos = self.qpos()
        if seed is not None:
            for name, value in zip(list(LEFT_JOINT_NAMES) + list(LIFTER_JOINT_NAMES), np.asarray(seed, float)):
                seed_qpos[plant.model.joint(name).qposadr[0]] = value
        tolerances = dict(position_tol_m=0.0002, rotation_tol_rad=0.002) if strict else {}
        outcome = self.ad._kinematics.solve(
            T_base[:3, 3], T_base[:3, :3], seed_qpos=seed_qpos, free_lifter=free_lifter,
            range_tolerance_rad=0.0, **tolerances,
        )
        if not outcome.ok:
            return None
        q10 = np.array(outcome.joint_positions, dtype=np.float64)
        torso_sum = float(np.sum(q10[7:10]))
        limit = LIFTER_COMMAND_LIMIT_RAD
        if abs(torso_sum) > limit:
            # Project the torso pitch under the hard 30 deg limit (with servo-transient
            # margin), then re-solve the arm with the projected lifter (the documented
            # active-set projection).
            q10[7:10] *= limit / abs(torso_sum)
            seed = self.qpos()
            for name, value in zip(list(LEFT_JOINT_NAMES) + list(LIFTER_JOINT_NAMES), q10):
                seed[plant.model.joint(name).qposadr[0]] = value
            arm = self.ad._kinematics.solve(
                T_base[:3, 3], T_base[:3, :3], seed_qpos=seed, range_tolerance_rad=0.0, **tolerances
            )
            if not arm.ok:
                return None
            q10 = np.concatenate([np.asarray(arm.joint_positions, float), q10[7:10]])
        return q10

    def current_10dof(self) -> np.ndarray:
        return np.concatenate([self.current_joints(), self.current_lifter()])

    def _measured_start(self, measured: np.ndarray) -> np.ndarray | None:
        """Accept tiny PD servo overshoot (<= 2 mrad arm, <= 4 mrad lifter pitch sum)
        while keeping the corrected command strictly within LIFTER_COMMAND_LIMIT_RAD (29.5 deg)."""
        q_start = self.planner.measured_start(measured)
        if q_start is not None:
            return q_start
        q10 = np.asarray(measured, dtype=np.float64)
        if q10.shape != (10,) or not np.all(np.isfinite(q10)):
            return None
        bounded = np.clip(q10, self.planner._lo, self.planner._hi)
        arm_err = float(np.max(np.abs(q10[:7] - bounded[:7])))
        lifter_err = float(np.max(np.abs(q10[7:10] - bounded[7:10])))
        lifter_sum = float(np.sum(bounded[7:10]))
        sum_over = max(0.0, abs(lifter_sum) - LIFTER_COMMAND_LIMIT_RAD)
        # Gravity droop at the 29.5 deg command cap can reach ~29.52-29.70 deg
        # (still well below the 30.0 deg hard ceiling). Project uniformly back
        # onto the 29.5 deg command limit before collision-validating both poses.
        if sum_over > 0.0 and sum_over <= 4e-3:
            bounded[7:10] -= np.sign(lifter_sum) * (sum_over / 3.0)
            bounded = np.clip(bounded, self.planner._lo, self.planner._hi)
        if arm_err <= 2e-3 and lifter_err <= 2e-3 and sum_over <= 4e-3 and self.planner.valid(bounded):
            return bounded
        return None

    def move_line_10dof(self, T_target: np.ndarray, *, holding: bool,
                        free_lifter: bool = True, check_clearance: bool = False) -> bool:
        """Cartesian line at 4 mm spacing, 10-DoF IK seeded from the previous waypoint,
        rejecting steps above MAX_JOINT_JUMP_RAD after bounded refinement."""
        from scipy.spatial.transform import Rotation, Slerp

        self.execution = self.failure = None
        plant = self.ad.native_env
        T0 = self.current_tcp()
        distance = float(np.linalg.norm(T_target[:3, 3] - T0[:3, 3]))
        rotation_delta = Rotation.from_matrix(T0[:3, :3].T @ T_target[:3, :3]).magnitude()
        steps = max(2, int(math.ceil(distance / CART_STEP_M)))
        q0 = Rotation.from_matrix(T0[:3, :3])
        q1 = Rotation.from_matrix(T_target[:3, :3])
        if np.dot(q0.as_quat(), q1.as_quat()) < 0:
            q1 = Rotation.from_quat(-q1.as_quat())
        slerp = Slerp([0.0, 1.0], Rotation.concatenate([q0, q1]))
        measured = self.current_10dof()
        q_prev = self._measured_start(measured)
        if q_prev is None:
            return self._fail(ErrorCode.PLANNING_FAILED, "invalid_joint_target",
                              "measured starting joints exceed the allowed range")
        if not np.array_equal(q_prev, measured):
            base_qpos = self.qpos()
            if self.public_qpos is None:
                self.planner.sync_mocap(plant.data)
            if any(self.planner.collides(q, base_qpos, holding=holding) for q in (measured, q_prev)):
                return self._fail(ErrorCode.PLANNING_FAILED, "start_in_collision",
                                  "measured start correction failed collision validation")
        waypoints = [q_prev]
        pending = [(s, 0) for s in np.linspace(0.0, 1.0, steps + 1)[:0:-1]]
        previous_s = 0.0
        refinements = 0
        while pending:
            s, depth = pending.pop()
            T = np.eye(4)
            T[:3, :3] = slerp(float(s)).as_matrix()
            T[:3, 3] = T0[:3, 3] + float(s) * (T_target[:3, 3] - T0[:3, 3])
            q = self.solve_10dof(T, q_prev, free_lifter=free_lifter)
            if q is not None and np.asarray(q).shape[0] == 7:
                # Arm-only solve (lifter locked): carry the current lifter values along.
                q = np.concatenate([np.asarray(q, float), np.asarray(q_prev[7:10], float)])
            # A loaded approach near a wrist limit can require a smaller
            # Cartesian increment. Resolve both halves afresh from the last
            # accepted configuration, without interpolating across an IK jump.
            jumped = q is not None and float(np.max(np.abs(q - q_prev))) > MAX_JOINT_JUMP_RAD
            if (q is None or jumped) and holding and check_clearance and depth < 2 and refinements < 12:
                pending.append((s, depth + 1))
                pending.append(((previous_s + s) / 2, depth + 1))
                refinements += 1
                continue
            if q is None:
                print(f"  line: IK failed at {s:.2f} (dist {distance*1000:.0f} mm, "
                      f"rot {np.degrees(rotation_delta):.0f} deg)", flush=True)
                return self._fail(ErrorCode.IK_FAILED, "waypoint_ik_failed",
                                  "10-DoF IK did not converge at a Cartesian waypoint")
            if jumped:
                print(f"  line: branch jump {np.max(np.abs(q - q_prev)):.3f} rad at {s:.2f}",
                      flush=True)
                return self._fail(ErrorCode.PLANNING_FAILED, "ik_branch_jump",
                                  "Cartesian waypoints changed IK branches")
            waypoints.append(q)
            q_prev = q
            previous_s = s
        base_qpos = self.qpos()
        if self.public_qpos is None:
            self.planner.sync_mocap(plant.data)
        # Contact strokes have their own hand/fixture CAD checks. Never waive
        # robot self-collision or permit non-pad contacts with a held casting.
        if not check_clearance and self.public_qpos is not None:
            for qa, qb in zip(waypoints, waypoints[1:]):
                steps = max(1, int(np.ceil(np.max(np.abs(qb - qa)) / 0.02)))
                for q in np.linspace(qa, qb, steps + 1):
                    if self.planner.collides(q, base_qpos, holding=holding, contact_phase=True):
                        return self._fail(ErrorCode.PLANNING_FAILED, "contact_path_collision",
                                          "Contact stroke collides with robot or held casting")
        for q in waypoints[1:]:
            if not self.planner.valid(q):
                print("  line: invalid joint or torso angle", flush=True)
                return self._fail(ErrorCode.PLANNING_FAILED, "invalid_joint_target",
                                  "a Cartesian waypoint exceeds a joint or torso limit")
        if check_clearance:
            try:
                waypoints = self.planner.densify(
                    waypoints,
                    base_qpos,
                    holding=holding,
                    deadline=time.monotonic() + float(getattr(self, "planning_timeout_s", PLANNING_TIMEOUT_S)),
                )
            except PlanningDeadlineExceeded as exc:
                return self._fail(ErrorCode.TIMEOUT, "planning_timeout", str(exc))
            except ValueError as exc:
                print(f"  line: clearance check failed: {exc}", flush=True)
                return self._fail(ErrorCode.PLANNING_FAILED, "clearance_check_failed",
                                  "Cartesian line failed collision validation")
        if self.trace:
            self.trace.target = T_target
        return self.execute(waypoints)

    def branch_solutions(self, target):
        """Explore alternate end configurations only in public fixed-base planning."""
        from .branch_ik import BranchIK

        if self.public_qpos is None:
            return
        if not hasattr(self, "_branch_solver"):
            self._branch_solver = BranchIK(self.ad.native_env.model, self.public_qpos)
        yield from self._branch_solver.solutions(target, self.current_10dof())

    def transit(self, T_target: np.ndarray, *, holding: bool,
                free_lifter: bool = True) -> bool:
        self.execution = self.failure = None
        plant = self.ad.native_env
        base_qpos = self.qpos()
        measured = self.current_10dof()
        start = self._measured_start(measured)
        if start is None:
            return self._fail(ErrorCode.PLANNING_FAILED, "invalid_joint_target",
                              "measured starting joints exceed the allowed range")
        if not np.array_equal(start, measured):
            if self.public_qpos is None:
                self.planner.sync_mocap(plant.data)
            if any(self.planner.collides(q, base_qpos, holding=holding) for q in (measured, start)):
                return self._fail(ErrorCode.PLANNING_FAILED, "start_in_collision",
                                  "measured start correction failed collision validation")
        lock_lifter = (holding and not bool(getattr(self, "prefer_coupled_transfer", False))) or not free_lifter
        if self.transit_seed is not None:
            # The hint only selects a solution of the requested pose. It never
            # bypasses FK, joint, collision, timing or RRT validation.
            q10 = self.solve_10dof(T_target, self.transit_seed, strict=True)
            if q10 is None:
                return self._fail(ErrorCode.IK_FAILED, "pregrasp_seed_failed",
                                  "could not reproduce the previewed arm posture")
        else:
            q10 = self.solve_10dof(T_target, free_lifter=not lock_lifter, strict=holding)
        if q10 is None and holding and free_lifter:
            print("  transit: locked-lifter IK infeasible, solving coupled 10-DoF target", flush=True)
            lock_lifter = False
            q10 = self.solve_10dof(T_target, free_lifter=True, strict=True)
        if q10 is None and free_lifter:
            q10 = next((q for q in self.branch_solutions(T_target)
                        if self.planner.valid(q) and not self.planner.collides(
                            q, base_qpos, holding=holding)), None)
        if q10 is None:
            print(f"  transit: target IK failed (locked lifter={lock_lifter})", flush=True)
            return self._fail(ErrorCode.IK_FAILED, "goal_ik_failed", "10-DoF IK did not converge")
        if lock_lifter:
            q10 = np.concatenate([q10[:7], start[7:10]])
        goal_qpos = base_qpos.copy()
        for name, value in zip(LEFT_JOINT_NAMES + LIFTER_JOINT_NAMES, q10):
            goal_qpos[plant.model.joint(name).qposadr[0]] = value
        fk = self.ad._kinematics.tcp_pose(goal_qpos)
        error_m = np.linalg.norm(fk[:3, 3] - T_target[:3, 3])
        error_rad = Rotation.from_matrix(T_target[:3, :3].T @ fk[:3, :3]).magnitude()
        print(f"  transit: goal FK error={1000 * error_m:.4f} mm, "
              f"{np.degrees(error_rad):.4f} deg", flush=True)
        position_tol, rotation_tol = (
            (0.0002, 0.002) if holding else (DEFAULT_POSITION_TOL_M, DEFAULT_ROTATION_TOL_RAD)
        )
        if error_m > position_tol or error_rad > rotation_tol:
            return self._fail(ErrorCode.IK_FAILED, "goal_fk_mismatch", "IK output is outside the TCP tolerance")
        lifter_target = np.asarray(q10[7:10], float)
        if abs(float(np.sum(lifter_target))) > TORSO_PITCH_MAX_RAD + 1e-6:
            print(f"  transit: lifter sum {np.degrees(abs(float(np.sum(lifter_target)))):.1f} deg",
                  flush=True)
            return self._fail(ErrorCode.PLANNING_FAILED, "invalid_joint_target",
                              "target exceeds the torso limit")
        if not self.planner.valid(q10):
            print(f"  transit: target invalid (torso sum "
                  f"{np.degrees(abs(float(np.sum(q10[7:10])))):.1f} deg)", flush=True)
            return self._fail(ErrorCode.PLANNING_FAILED, "invalid_joint_target",
                              "target exceeds a joint or torso limit")
        if self.public_qpos is None:
            self.planner.sync_mocap(plant.data)
        # Plan and check in the full 10-DoF space; the executed frames are exactly the
        # densified frames the planner validated (no arm-path/lifter-interpolation split).
        # Use wider clearance (8 mm) + gentler step resolution (0.016 rad/step) on
        # horizontal-approach spindle transfers so servo lag does not clip spindle_nose,
        # while keeping vertical-approach rotary transfers at standard 5 mm / 0.02 rad.
        timeout_s = float(getattr(self, "planning_timeout_s", PLANNING_TIMEOUT_S))
        deadline = time.monotonic() + timeout_s
        base_clearance = self.planner.clearance_m
        horizontal_carry = holding and abs(float(T_target[2, 1])) < 0.5
        clearances = (max(base_clearance, 0.008), base_clearance) if horizontal_carry else (base_clearance,)
        plan_res = 0.018 if horizontal_carry else 0.02
        path = None
        active_clearance = base_clearance
        try:
            for c_idx, clr in enumerate(clearances):
                self.planner.clearance_m = clr
                active_clearance = clr
                sub_deadline = (
                    min(deadline, time.monotonic() + 0.45 * timeout_s)
                    if (lock_lifter and holding and free_lifter)
                    else deadline
                )
                if c_idx == 0 and len(clearances) > 1:
                    sub_deadline = min(sub_deadline, time.monotonic() + 0.30 * timeout_s)
                path = self.planner.plan(
                    start, q10, base_qpos, holding=holding, lock_lifter=lock_lifter,
                    resolution=plan_res, deadline=sub_deadline
                )
                if path is not None:
                    break
            if path is None and lock_lifter and holding and free_lifter and time.monotonic() < deadline:
                reason0 = self.planner.failure_reason or "no_path"
                if reason0 in ("goal_in_collision", "no_path", "planning_timeout"):
                    q10_free = self.solve_10dof(T_target, free_lifter=True, strict=True)
                    if q10_free is not None and self.planner.valid(q10_free):
                        print(
                            f"  transit: locked-lifter {reason0}, retrying coupled 10-DoF",
                            flush=True,
                        )
                        lock_lifter = False
                        q10 = q10_free
                        for c_idx, clr in enumerate(clearances):
                            self.planner.clearance_m = clr
                            active_clearance = clr
                            sub_deadline = (
                                min(deadline, time.monotonic() + 0.55 * max(0.5, deadline - time.monotonic()))
                                if c_idx == 0 and len(clearances) > 1
                                else deadline
                            )
                            path = self.planner.plan(
                                start, q10, base_qpos, holding=holding, lock_lifter=False,
                                resolution=plan_res, deadline=sub_deadline
                            )
                            if path is not None:
                                break
            if (path is None and free_lifter and self.retry_goal_collision and self.transit_seed is None
                    and self.planner.failure_reason == "goal_in_collision"
                    and time.monotonic() < deadline):
                for other in self.branch_solutions(T_target):
                    if time.monotonic() >= deadline:
                        break
                    if not self.planner.valid(other) or self.planner.collides(
                            other, base_qpos, holding=holding):
                        continue
                    path = self.planner.plan(
                        start, other, base_qpos, holding=holding, lock_lifter=False,
                        resolution=plan_res, deadline=deadline,
                    )
                    if path is not None:
                        break
            if path is None:
                reason = self.planner.failure_reason or "no_path"
                messages = {
                    "goal_in_collision": "10-DoF target configuration is in collision",
                    "start_in_collision": "10-DoF start configuration is in collision",
                    "invalid_joint_target": "10-DoF start or target configuration is invalid",
                    "no_path": "no collision-free 10-DoF path found within the search budget",
                    "planning_timeout": "10-DoF collision planning exceeded its wall-clock budget",
                }
                print(f"  transit: {reason} ({self.planner.collision_checks} checks)", flush=True)
                code = ErrorCode.TIMEOUT if reason == "planning_timeout" else ErrorCode.PLANNING_FAILED
                return self._fail(code, reason, messages[reason])
            try:
                self.planner.clearance_m = active_clearance
                dense = self.planner.densify(
                    path,
                    base_qpos,
                    holding=holding,
                    resolution=plan_res,
                    deadline=deadline,
                )
            except PlanningDeadlineExceeded as exc:
                return self._fail(ErrorCode.TIMEOUT, "planning_timeout", str(exc))
            except ValueError as exc:
                print(f"  transit: densify rejected: {exc}", flush=True)
                return self._fail(ErrorCode.PLANNING_FAILED, "clearance_check_failed",
                                  "10-DoF transit failed collision validation after resampling")
        finally:
            self.planner.clearance_m = base_clearance
        print(f"  transit: {len(dense)} waypoints, dt={self.ad.control_period_s:.3f}s, "
              f"max increment={np.abs(np.diff(dense, axis=0)).max():.4f} rad", flush=True)
        if self.trace:
            self.trace.target = T_target
        ok = self.execute(dense)
        if not ok and self.trace:
            print(f"  transit evidence={self.trace.sample()}", flush=True)
        if self.public_qpos is None:
            actual = tcp_pose(self.ad)
            error_mm = 1000.0 * np.linalg.norm(actual[:3, 3] - T_target[:3, 3])
            print(f"  transit: measured TCP error={error_mm:.3f} mm", flush=True)
        return ok

    def grasp(self, disk: np.ndarray, feed_deg: float, label: str = "grasp",
              candidate: tuple[float, float, float, float, float] | None = None) -> bool:
        self.ad.set_gripper(1.0)  # open
        pitches = (candidate[0],) if candidate else PITCH_PROBES_DEG
        slides = (candidate[1:3],) if candidate else SLIDE_CANDIDATES_MM
        for pitch in pitches:
            for d_horiz, up_mm in slides:
                print(f"  [{label}] try pitch={pitch} slide=({d_horiz},{up_mm})mm", flush=True)
                start, grasp = grasp_targets(disk, feed_deg, pitch, d_horiz, up_mm)
                if candidate:
                    correction = (0.001 * candidate[3] - TCP_PAST_CENTRE_M) * grasp[:3, 2]
                    correction[2] += candidate[4] * 0.001
                    start[:3, 3] += correction
                    grasp[:3, 3] += correction
                    print(f"  [{label}] target_tcp={grasp[:3, 3].round(6)}", flush=True)
                if self.trace:
                    self.trace.stage = "grasp_transit"
                if not self.transit(start, holding=False):
                    continue
                if self.trace:
                    self.trace.stage = "grasp_slide"
                if not self.move_line_10dof(grasp, holding=False):
                    print("  grasp: slide line failed", flush=True)
                    continue
                self.ad.set_gripper(0.0)
                plant = self.ad.native_env
                pads = np.round(plant.world.pad_forces(), 2)
                error_mm = 1000.0 * np.linalg.norm(tcp_pose(self.ad)[:3, 3] - grasp[:3, 3])
                disk_shift_mm = 1000.0 * (disk_pose(self.ad)[:3, 3] - disk[:3, 3])
                print(f"  [{label}] close t={plant.time:.3f}s pads_N={pads} "
                      f"tcp_error_mm={error_mm:.2f} disk_shift_mm={disk_shift_mm.round(2)} "
                      f"jaw_m={plant.jaw_position():.4f}", flush=True)
                if held(self.ad):
                    # Verify the grip with a small lift before committing to this candidate.
                    grasp_pose = tcp_pose(self.ad)
                    probe = grasp_pose.copy()
                    probe[2, 3] += 0.03
                    if self.trace:
                        self.trace.stage = "grasp_probe"
                    probed = self.move_line_10dof(probe, holding=True, free_lifter=False)
                    print(f"  [{label}] probe t={plant.time:.3f}s motion={probed} "
                          f"pads_N={plant.world.pad_forces().round(2)} "
                          f"part={disk_pose(self.ad)[:3, 3].round(6)}", flush=True)
                    if probed and held(self.ad):
                        print(f"  [{label}] pitch={pitch} slide=({d_horiz},{up_mm})mm held=True "
                              f"jaw={self.ad.native_env.jaw_position():.4f}", flush=True)
                        return True
                print(f"  [{label}] pitch={pitch} slide=({d_horiz},{up_mm})mm no grip", flush=True)
                self.ad.set_gripper(1.0)
        return False

    def lift(self, dz: float = LIFT_TARGET_M, label: str = "lift") -> bool:
        T = tcp_pose(self.ad)
        T[2, 3] += float(dz)
        ok = self.move_line_10dof(T, holding=True, free_lifter=False)
        print(f"  [{label}] line_10dof={ok} held={held(self.ad)}", flush=True)
        return ok and held(self.ad)

    def place(self, seat_pose: np.ndarray, tcp_from_disk: np.ndarray, label: str,
              *, stop_above_pins: bool = False) -> bool:
        target = seat_pose @ np.linalg.inv(tcp_from_disk)
        pre = target.copy()
        pre[2, 3] += 0.11 if stop_above_pins else 0.08
        if self.trace:
            self.trace.stage = "transit"
            self.trace.target = pre
            self.trace.sample()
        if stop_above_pins:
            moved = self.move_line_10dof(pre, holding=True, check_clearance=True)
        else:
            moved = self.transit(pre, holding=True)
        if not moved:
            print(f"  [{label}] transit failed", flush=True)
            return False
        if self.trace:
            self.trace.stage = "transit_end"
            print(f"  [{label}] {self.trace.sample()}", flush=True)
        if not held(self.ad) or (self.trace and self.trace.lost_grip):
            print(f"  [{label}] grip lost during transit to the seat", flush=True)
            return False
        # Re-measure the grasp transform after the transit: the casting may have shifted a
        # few mm in the pads, and the seat pose must be derived from the CURRENT transform.
        current_tcp_from_disk = np.linalg.inv(tcp_pose(self.ad)) @ disk_pose(self.ad)
        target = seat_pose @ np.linalg.inv(current_tcp_from_disk)
        # Chunked descent diagnostic: locate exactly where the grip is lost.
        from scipy.spatial.transform import Rotation, Slerp
        T_start = tcp_pose(self.ad)
        q0 = Rotation.from_matrix(T_start[:3, :3])
        q1 = Rotation.from_matrix(target[:3, :3])
        if np.dot(q0.as_quat(), q1.as_quat()) < 0:
            q1 = Rotation.from_quat(-q1.as_quat())
        slerp = Slerp([0.0, 1.0], Rotation.concatenate([q0, q1]))
        fractions = (0.15,) if stop_above_pins else (0.25, 0.5, 0.75, 1.0)
        for k, frac in enumerate(fractions, start=1):
            Tk = np.eye(4)
            Tk[:3, :3] = slerp(frac).as_matrix()
            Tk[:3, 3] = T_start[:3, 3] + frac * (target[:3, 3] - T_start[:3, 3])
            if self.trace:
                self.trace.stage = f"descent_{k}"
                self.trace.target = Tk
                self.trace.sample()
            if not self.move_line_10dof(
                Tk, holding=True, free_lifter=False, check_clearance=stop_above_pins
            ):
                print(f"  [{label}] descent line failed at chunk {k}", flush=True)
                return False
            plant = self.ad.native_env
            print(f"  [{label}] descent chunk {k}/4 held={held(self.ad)} "
                  f"jaw={round(plant.jaw_position(), 4)}", flush=True)
            if not held(self.ad):
                print(f"  [{label}] grip lost during the descent (chunk {k})", flush=True)
                return False
            if stop_above_pins:
                trace = self.trace
                trace.stage = "gate_end"
                row = trace.sample()
                passed = (
                    not trace.lost_grip and not trace.base_moved
                    and trace.peak_lean <= 30.0 and trace.peak_right_error <= 0.02
                    and row["unintended_N"] == 0.0 and row["gap_mm"] >= 5.0
                    and trace.peak_payload_contact == 0.0
                    and abs(row["yaw_error_deg"]) <= 2.0 and trace.peak_tilt <= 3.0
                    and abs(abs(row["yaw_delta_deg"]) - 25.7) <= 2.0
                )
                print(f"  [{label}] clearance gate passed={passed} "
                      f"peak_tilt={trace.peak_tilt:.2f} peak_lifter={trace.peak_lean:.2f} "
                      f"peak_right_error={trace.peak_right_error:.4f} {row}", flush=True)
                return passed
        self.ad.set_gripper(1.0)
        print(f"  [{label}] released held={held(self.ad)}", flush=True)
        # Diagnostic: seat-pose error of the released casting + evaluator evidence.
        self.ad._settle(0.35)
        plant = self.ad.native_env
        P = frame(plant.data.body("workpiece"))
        seat = self.ad._seats["rotary"]
        ev = seat.error(np.asarray(P, float))
        delta = (np.asarray(P[:3, 3], float) - np.asarray(seat.pose, float)[:3, 3]) * 1000
        print(f"  [{label}] seat delta mm={np.round(delta, 1).tolist()} clock={ev['clock_deg']} "
              f"clock_err={ev['clock_error_deg']} lat={ev['lateral_mm']} depth={ev['depth_mm']} "
              f"tilt={ev['tilt_deg']} in_window={ev['in_window']}", flush=True)
        ok_ev, ev_full = self.ad._score_seat("rotary")
        print(f"  [{label}] seat_check ok={ok_ev} "
              f"failed={None if ev_full is None else ev_full.get('failed')}", flush=True)
        retreat = tcp_pose(self.ad)
        retreat[2, 3] += 0.10
        self.transit(retreat, holding=False)
        return True

    def insert(self, seat_pose: np.ndarray, tcp_from_disk: np.ndarray, normal: np.ndarray,
               label: str) -> bool:
        target = seat_pose @ np.linalg.inv(tcp_from_disk)
        pre = target.copy()
        pre[:3, 3] += unit(normal) * 0.10
        if not self.transit(pre, holding=True):
            print(f"  [{label}] transit failed", flush=True)
            return False
        if not self.move_line_10dof(target, holding=True):
            print(f"  [{label}] insertion line failed", flush=True)
            return False
        self.ad.set_gripper(1.0)
        print(f"  [{label}] released held={held(self.ad)}", flush=True)
        retreat = tcp_pose(self.ad)
        retreat[:3, 3] += unit(normal) * 0.08
        self.transit(retreat, holding=False)
        return True
