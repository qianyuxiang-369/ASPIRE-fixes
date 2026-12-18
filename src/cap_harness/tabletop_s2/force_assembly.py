"""10 ms closed-loop visual servo and force-guided seating primitives for Tabletop S2.

Uses only public observations (joint encoders, wrist 6-axis F/T, onboard RGB-D) and
executes through the adapter's 2 ms audited plant stepping loop.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import math

import numpy as np
from scipy.spatial.transform import Rotation

from cap_harness.geometry import matrix_to_pose

from .assembly_vision import (
    fit_part,
    measure_drum_axis,
    measure_fixture_face_offset,
    measure_spindle_axis,
)
from .kinematics import LIFTER_COMMAND_LIMIT_RAD, LIFTER_JOINT_NAMES
from .rotary_planner import CLOCKS
from .rotary_vision import HALF_HEIGHT_M
from .transit_planner import JOINTS_10

TICK_STEPS = 5  # 5 * 2 ms = 10 ms closed-loop period
DT_S = 0.002 * TICK_STEPS


class MotionStopped(Exception):
    """Stop without opening the gripper."""


def _budget(recorder, steps):
    if recorder is not None and getattr(recorder, "max_steps", None) is not None:
        if recorder.step_count + steps > recorder.max_steps:
            recorder.terminal_reason = "step_limit"
            raise MotionStopped("step_budget_exhausted")


def _rot_about(axis: np.ndarray, point: np.ndarray, deg: float) -> np.ndarray:
    R = Rotation.from_rotvec(np.radians(deg) * np.asarray(axis, dtype=np.float64)).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = point - R @ point
    return T


def _rotary_unwind_deg(gap_m: float, drift_deg: float, pin_retries: int) -> float:
    """Bound the correction of passive clock drift at a shallow supported seat.

    A discrete search already changed the reference heading. Its commands
    must not be treated as drift accumulated from tangential force. The gain
    and dead band are empirical, not a measurement of the final part angle.
    """
    if pin_retries:
        return 0.0
    if gap_m <= 0.0:
        # With the face already loaded, counter-rotation can wedge the
        # eccentric pin. Take up tangential play in the compliant direction.
        if abs(drift_deg) < 0.08:
            return 0.0
        return float(np.clip(6.0 * drift_deg, -0.75, 0.75))
    if gap_m <= 0.0012:
        # For a nearly seated disk only unwind large excursions, at most
        # back to the pre-contact heading.
        if abs(drift_deg) <= 0.5:
            return 0.0
        return float(np.clip(-drift_deg, -0.8, 0.8))
    if abs(drift_deg) <= 0.15:
        return 0.0
    return float(np.clip(-3.25 * drift_deg, -1.2, 1.2))


class ForceLoopController:
    """10 ms minimum-norm 10-DoF differential IK + wrist F/T controller."""

    def __init__(self, adapter) -> None:
        import mujoco

        self.mj = mujoco
        self.recorder = None
        self.adapter = adapter
        self.plant = adapter.native_env
        self.model = self.plant.model
        self.kdata = mujoco.MjData(self.model)
        self.joint_ids = [int(self.model.joint(n).id) for n in JOINTS_10]
        self.qpos_adr = [int(self.model.joint(n).qposadr[0]) for n in JOINTS_10]
        self.dof_adr = [int(self.model.joint(n).dofadr[0]) for n in JOINTS_10]
        self.limits = np.array([self.model.joint(n).range for n in JOINTS_10], dtype=np.float64)
        self.lifter_actuators = [int(self.model.actuator(f"s2_{n}").id) for n in LIFTER_JOINT_NAMES]
        self.tcp_site = int(self.model.site("pneumatic_grasp_tcp").id)
        self.ft_site = int(self.model.site("sixforce_distal_face").id)
        self.q_cmd = self._read_q10()
        self.f0 = np.zeros(3)
        self.t0 = np.zeros(3)
        self.peak_force_N = 0.0
        self.ticks = 0

    def _read_q10(self) -> np.ndarray:
        qpos = self.adapter.encoder_qpos()
        return np.array([qpos[a] for a in self.qpos_adr], dtype=np.float64)

    def _fk(self, q10: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.kdata.qpos[:] = self.adapter.encoder_qpos()
        for adr, val in zip(self.qpos_adr, q10):
            self.kdata.qpos[adr] = float(val)
        self.mj.mj_kinematics(self.model, self.kdata)
        self.mj.mj_comPos(self.model, self.kdata)
        T = np.eye(4)
        T[:3, :3] = self.kdata.site_xmat[self.tcp_site].reshape(3, 3)
        T[:3, 3] = self.kdata.site_xpos[self.tcp_site]
        return T, self.kdata.site_xmat[self.ft_site].reshape(3, 3).copy()

    def current_tcp(self) -> np.ndarray:
        T, _ = self._fk(self.q_cmd)
        return T

    def encoder_tcp(self) -> np.ndarray:
        T, _ = self._fk(self._read_q10())
        return T

    def ft_position(self) -> np.ndarray:
        self._fk(self._read_q10())
        return self.kdata.site_xpos[self.ft_site].copy()

    def _ft_world(self) -> tuple[np.ndarray, np.ndarray]:
        wrench = self.adapter.get_wrist_wrench()
        _, R_ft = self._fk(self._read_q10())
        if not np.isfinite(np.r_[wrench["force_N"], wrench["torque_Nm"]]).all():
            raise MotionStopped("invalid_wrench")
        return (
            R_ft @ np.asarray(wrench["force_N"], dtype=np.float64),
            R_ft @ np.asarray(wrench["torque_Nm"], dtype=np.float64),
        )

    def _apply_q10(self, q10: np.ndarray) -> None:
        self.adapter._codec.apply(q10[:7])
        for act, val in zip(self.lifter_actuators, q10[7:10]):
            self.plant.set_controls(act, float(val))

    def tick(self) -> None:
        # Round partial 40 ms action periods up at each primitive boundary.
        if self.ticks % 4 == 0 and self.recorder is not None:
            _budget(self.recorder, 1)
            self.recorder.step_count += 1
        self._apply_q10(self.q_cmd)
        self.adapter._advance(TICK_STEPS)
        self.ticks += 1

    def tare(self, seconds: float = 0.20) -> None:
        n = max(5, int(round(seconds / DT_S)))
        samples = []
        for _ in range(n):
            self.tick()
            f, tq = self._ft_world()
            samples.append(np.r_[f, tq])
        mean = np.mean(samples, axis=0)
        self.f0 = mean[:3]
        self.t0 = mean[3:]

    def env_wrench(self, axis: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Environment force & torque on tool+casting in base_link, split along axis."""
        f, tq = self._ft_world()
        ef = -(f - self.f0)
        et = -(tq - self.t0)
        fa = float(ef @ axis)
        flat = ef - fa * axis
        self.peak_force_N = max(self.peak_force_N, float(np.linalg.norm(ef)))
        return fa, flat, et

    def _project_limits(self, q: np.ndarray) -> np.ndarray:
        q = np.clip(q, self.limits[:, 0] + 1e-4, self.limits[:, 1] - 1e-4)
        # Keep torso pitch sum strictly inside the benchmark ceiling.
        lifter_sum = float(np.sum(q[7:10]))
        if abs(lifter_sum) > LIFTER_COMMAND_LIMIT_RAD:
            excess = (abs(lifter_sum) - LIFTER_COMMAND_LIMIT_RAD) * np.sign(lifter_sum)
            q[7:10] -= excess / 3.0
            q[7:10] = np.clip(q[7:10], self.limits[7:10, 0] + 1e-4, self.limits[7:10, 1] - 1e-4)
        return q

    def solve_dls(
        self,
        target_tcp: np.ndarray,
        *,
        iters: int = 16,
        damping: float = 0.03,
        weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float]:
        """Minimum-norm damped least-squares 10-DoF IK seeded at current q_cmd."""
        q = self.q_cmd.copy()
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        dp = np.ones(3)
        da = np.ones(3)
        # Weight torso joints slightly higher in damping so small local moves prefer the arm.
        if weights is None:
            weights = np.array([1.0] * 7 + [0.35] * 3, dtype=np.float64)
        lo_lim = self.limits[:, 0] + 1e-4
        hi_lim = self.limits[:, 1] - 1e-4
        for _ in range(iters):
            T, _ = self._fk(q)
            dp = target_tcp[:3, 3] - T[:3, 3]
            da = Rotation.from_matrix(target_tcp[:3, :3] @ T[:3, :3].T).as_rotvec()
            if np.linalg.norm(dp) < 2e-6 and np.linalg.norm(da) < 2e-5:
                break
            self.mj.mj_jacSite(self.model, self.kdata, jacp, jacr, self.tcp_site)
            J = np.vstack((jacp[:, self.dof_adr], jacr[:, self.dof_adr]))
            err = np.r_[dp, da]
            w = weights.copy()
            J_eff = J.copy()
            lifter_sum = float(np.sum(q[7:10]))
            at_torso_cap = abs(lifter_sum) >= LIFTER_COMMAND_LIMIT_RAD - 2e-4
            torso_proj = False
            for _pass in range(3):
                Jw = J_eff * w[None, :]
                lhs = Jw @ Jw.T + (damping**2) * np.eye(6)
                dq = w * (Jw.T @ np.linalg.solve(lhs, err))
                changed = False
                if (
                    at_torso_cap
                    and not torso_proj
                    and float(np.sum(dq[7:10])) * math.copysign(1.0, lifter_sum) > 0
                ):
                    # Keep torso pitch sum constant while preserving its 2-DoF reach.
                    J_eff[:, 7:10] -= np.mean(J_eff[:, 7:10], axis=1, keepdims=True)
                    torso_proj = True
                    changed = True
                blocked = ((q >= hi_lim - 2e-4) & (dq > 0)) | ((q <= lo_lim + 2e-4) & (dq < 0))
                if np.any(blocked):
                    w[blocked] = 0.0
                    changed = True
                if not changed:
                    break
            step_max = float(np.max(np.abs(dq)))
            if step_max > 0.04:
                dq *= 0.04 / step_max
            q = self._project_limits(q + dq)
        T, _ = self._fk(q)
        dp = target_tcp[:3, 3] - T[:3, 3]
        da = Rotation.from_matrix(target_tcp[:3, :3] @ T[:3, :3].T).as_rotvec()
        return q, float(np.linalg.norm(dp)), float(np.linalg.norm(da))

    def step_to_tcp(self, target_tcp: np.ndarray) -> bool:
        q_next, pos_err, rot_err = self.solve_dls(target_tcp)
        if pos_err > 0.0004 or rot_err > 0.005:
            q_next, pos_err, rot_err = self.solve_dls(
                target_tcp, iters=48, damping=0.01, weights=np.ones(10, dtype=np.float64)
            )
        if (
            not np.isfinite(q_next).all()
            or abs(sum(q_next[7:])) > LIFTER_COMMAND_LIMIT_RAD + 1e-8
            or pos_err > 0.0004
            or rot_err > 0.005
        ):
            return False
        self.q_cmd = q_next
        self.tick()
        return True

    def move_linear(self, target_tcp: np.ndarray, *, speed_mps: float = 0.025) -> bool:
        start = self.current_tcp()
        dist = float(np.linalg.norm(target_tcp[:3, 3] - start[:3, 3]))
        ang = float(
            np.linalg.norm(Rotation.from_matrix(target_tcp[:3, :3] @ start[:3, :3].T).as_rotvec())
        )
        n_steps = max(1, int(math.ceil(max(dist / max(speed_mps * DT_S, 1e-6), ang / 0.005))))
        r_rel = Rotation.from_matrix(start[:3, :3].T @ target_tcp[:3, :3]).as_rotvec()
        for k in range(1, n_steps + 1):
            alpha = k / n_steps
            T = np.eye(4)
            T[:3, 3] = start[:3, 3] + alpha * (target_tcp[:3, 3] - start[:3, 3])
            T[:3, :3] = start[:3, :3] @ Rotation.from_rotvec(alpha * r_rel).as_matrix()
            if not self.step_to_tcp(T):
                return False
        return True


def _held(adapter):
    opening = (
        adapter.jaw_opening()
        if hasattr(adapter, "jaw_opening")
        else adapter.get_robot_state().gripper_positions["primary"]
    )
    return 0.04 < opening < 0.85


def _entry(adapter, fixture, face, part):
    if fixture not in ("rotary", "spindle"):
        raise MotionStopped("invalid_fixture")
    if not _held(adapter):
        raise MotionStopped("no_grasp")
    rel = np.linalg.inv(face) @ part
    gap = 0.034 if fixture == "rotary" else 0.045
    if (
        abs(rel[2, 3] - HALF_HEIGHT_M - gap) > 0.012
        or np.linalg.norm(rel[:2, 3]) > 0.012
        or rel[2, 2] < math.cos(math.radians(6))
    ):
        raise MotionStopped("outside_entry")
    yaw = np.degrees(np.arctan2(rel[1, 0], rel[0, 0]))
    angles = CLOCKS.values() if fixture == "rotary" else [CLOCKS["B1"]]
    error = min(((yaw - angle + 180) % 360 - 180 for angle in angles), key=abs)
    if abs(error) > 6:
        raise MotionStopped("wrong_clock")
    return error


def visual_servo_align(
    adapter,
    observe_points_fn: Callable[[], np.ndarray | tuple[np.ndarray, ...]],
    fixture_pose,
    tcp_from_part,
    *,
    fixture="rotary",
    max_iters=6,
    tol_mm=0.6,
    gain=0.6,
    clock_tol_deg=0.45,
    tilt_tol_deg=0.65,
    recorder=None,
):
    """Observe both bodies after every correction. Priors alone never certify alignment."""
    if (
        not 1 <= max_iters <= 12
        or not 0 < tol_mm <= 2
        or not 0 < clock_tol_deg <= 5
        or not 0 < tilt_tol_deg <= 5
    ):
        return {"ok": False, "converged": False, "reason": "invalid_request"}
    ctrl = ForceLoopController(adapter)
    ctrl.recorder = recorder
    face = fixture_pose.copy()
    att = tcp_from_part.copy()
    correction = 0.0
    diagnostics = {}
    locked_view: int | None = None
    xy_hist: list[np.ndarray] = []
    dz_hist: list[float] = []
    att_pos_hist: list[np.ndarray] = []
    att_rot_hist: list[np.ndarray] = []
    att_ref_rot = att[:3, :3].copy()
    residuals = []
    try:
        for it in range(1, max_iters + 1):
            tcp = ctrl.encoder_tcp()
            _entry(adapter, fixture, face, tcp @ att)
            # Pair measurements from the same optical frame and keep the same
            # camera across iterations so head-vs-wrist hand-eye bias cannot ping-pong.
            views = observe_points_fn()
            if isinstance(views, np.ndarray):
                views = (views,)
            candidates = (
                ((locked_view, views[locked_view]),)
                if locked_view is not None and locked_view < len(views)
                else tuple(enumerate(views))
            )
            xy = None
            for idx, pts in candidates:
                try:
                    xy_cand = (
                        measure_drum_axis(pts, fixture_pose)[0]
                        if fixture == "rotary"
                        else measure_spindle_axis(pts, fixture_pose)
                    )
                    if not np.isfinite(xy_cand).all() or np.linalg.norm(xy_cand) > 0.005:
                        continue
                    try:
                        part, stats = fit_part(pts, tcp @ att, gripped=True)
                    except ValueError:
                        part, stats = fit_part(pts[::-1], tcp @ att, gripped=True)
                    dz = measure_fixture_face_offset(pts, fixture_pose, xy_cand, fixture=fixture)
                    xy = xy_cand
                except ValueError:
                    continue
                if locked_view is None:
                    locked_view = idx
                break
            else:
                # For horizontal spindle insertion, the held casting at above_pins can
                # occlude the spindle rim. Reuse prior median xy_hist on the locked view,
                # or (on iter 1) reuse the head-surveyed spindle axis ONLY with view 0
                # (head camera) so head-vs-wrist hand-eye bias is never mixed.
                if fixture == "spindle":
                    fallback_views = (
                        candidates
                        if xy_hist
                        else tuple((idx, pts) for idx, pts in candidates if idx == 0)
                    )
                    for idx, pts in fallback_views:
                        try:
                            try:
                                part, stats = fit_part(pts, tcp @ att, gripped=True)
                            except ValueError:
                                part, stats = fit_part(pts[::-1], tcp @ att, gripped=True)
                            dz = None
                            if locked_view is None:
                                locked_view = idx
                            if not xy_hist:
                                xy = np.zeros(2, dtype=np.float64)
                            break
                        except ValueError:
                            continue
                    else:
                        raise MotionStopped("paired_depth_unresolved")
                else:
                    raise MotionStopped("paired_depth_unresolved")
            att_meas = np.linalg.inv(tcp) @ part
            att_pos_hist.append(att_meas[:3, 3].copy())
            att_rot_hist.append(Rotation.from_matrix(att_ref_rot.T @ att_meas[:3, :3]).as_rotvec())
            att = np.eye(4)
            att[:3, 3] = np.median(np.asarray(att_pos_hist, dtype=np.float64), axis=0)
            att[:3, :3] = (
                att_ref_rot
                @ Rotation.from_rotvec(
                    np.median(np.asarray(att_rot_hist, dtype=np.float64), axis=0)
                ).as_matrix()
            )
            part = tcp @ att
            if xy is not None:
                xy_hist.append(xy.copy())
            xy_med = np.median(np.asarray(xy_hist, dtype=np.float64), axis=0)
            face[:3, 3] = fixture_pose[:3, 3] + fixture_pose[:3, :2] @ xy_med
            if dz is not None:
                dz_hist.append(float(dz))
            if dz_hist:
                face[:3, 3] = face[:3, 3] + fixture_pose[:3, 2] * float(np.median(dz_hist))
            clock_error = _entry(adapter, fixture, face, part)
            err = face[:3, :2].T @ (face[:3, 3] - part[:3, 3])
            residual = float(np.linalg.norm(err))
            tilt = np.cross(part[:3, 2], face[:3, 2])
            tilt_norm = float(np.linalg.norm(tilt))
            diagnostics = dict(
                residual_mm=residual * 1000,
                tilt_deg=math.degrees(math.asin(tilt_norm)),
                clock_error_deg=clock_error,
                total_correction_mm=correction * 1000,
            )
            residuals.append(round(residual * 1000, 5))
            diagnostics["residual_history_mm"] = residuals.copy()
            if (
                residual * 1000 <= tol_mm
                and diagnostics["tilt_deg"] <= tilt_tol_deg
                and abs(clock_error) <= clock_tol_deg
            ):
                return {
                    "ok": True,
                    "converged": True,
                    "iterations": it,
                    "fixture": fixture,
                    **diagnostics,
                    "fit_stats": stats,
                    "fixture_pose": matrix_to_pose(face, frame="base_link"),
                    "tcp_from_part": matrix_to_pose(att, frame="tcp"),
                }
            if it == max_iters:
                raise MotionStopped("alignment_not_converged")
            step = face[:3, :2] @ err * min(gain, 0.003 / max(residual, 1e-9))
            correction += float(np.linalg.norm(step))
            if correction > 0.009:
                raise MotionStopped("correction_limit")
            target = ctrl.current_tcp()
            turn = tilt.copy()
            if abs(clock_error) > clock_tol_deg:
                turn -= math.radians(clock_error) * face[:3, 2]
            R = Rotation.from_rotvec(
                turn * min(gain, 0.025 / max(np.linalg.norm(turn), 1e-9))
            ).as_matrix()
            target[:3, :3] = R @ target[:3, :3]
            center = part[:3, 3]
            target[:3, 3] = center + R @ (target[:3, 3] - center) + step
            if not ctrl.move_linear(target, speed_mps=0.012):
                raise MotionStopped("ik_failed")
    except (ValueError, MotionStopped) as exc:
        return {
            "ok": False,
            "converged": False,
            "iterations": it,
            "reason": str(exc),
            **diagnostics,
        }


def _seat(adapter, face, att, fixture, release, withdraw_m, recorder):
    """Guarded insertion. Departure requires sustained support at measured depth."""
    rotary = fixture == "rotary"
    if type(release) is not bool or not 0.03 <= withdraw_m <= 0.10:
        return {"ok": False, "released": False, "reason": "invalid_request"}
    ctrl = ForceLoopController(adapter)
    ctrl.recorder = recorder
    axis = face[:3, 2]
    shift = np.zeros(3)
    tilt = np.zeros(3)
    clock = 0.0
    pivot_turn = 0.0
    pivot_shift = np.zeros(3)
    travel = 0.0
    released = bottomed = pin_contact = False
    streak = 0
    reason = None
    gap = None
    stage = "entry"
    # The eccentric pin is 39.5 mm off centre at 254 degrees.
    phi = math.radians(254)
    tangent = face[:3, :2] @ np.array([-math.sin(phi), math.cos(phi)])
    search = iter((0.9, -1.8, 2.7, -3.6))
    stalled = 0
    best_gap = float("inf")
    pilot_retries = pin_retries = 0
    radial = np.cross(tangent, axis)
    up_perp = np.array([0.0, 0.0, 1.0]) - float(axis[2]) * axis
    up_norm = float(np.linalg.norm(up_perp))
    up_perp = up_perp / up_norm if up_norm > 1e-6 else face[:3, 1].copy()
    gd = -up_perp
    pin_gain = np.array([0.00025, 0.50])  # m and degrees
    previous = np.zeros(2)
    turn_left = 0.0
    backoff = 0.0
    nudge = np.zeros(3)
    vel = 0.0
    tau_ema = np.zeros(3)
    ft_pos_fn = getattr(ctrl, "ft_position", None)
    fa_abort = 12.0 if rotary else 22.0
    lat_abort = 11.0 if rotary else 22.0
    samples = deque(maxlen=24)
    support_delta = None
    post_release = []

    def feedback(*, limit=None):
        nonlocal gap
        if not _held(adapter):
            raise MotionStopped("grasp_lost")
        current = ctrl.encoder_tcp() @ att
        gap = float((current[:3, 3] - face[:3, 3]) @ axis) - HALF_HEIGHT_M
        axial, side, moment = ctrl.env_wrench(axis)
        if not np.isfinite(np.r_[gap, axial, side, moment]).all():
            raise MotionStopped("invalid_feedback")
        lateral_n = float(np.linalg.norm(side))
        samples.append(
            {
                "tick": ctrl.ticks,
                "stage": stage,
                "gap_mm": round(gap * 1000, 3),
                "axial_N": round(axial, 3),
                "lateral_N": round(lateral_n, 3),
                "up_N": round(float((side + axial * axis) @ up_perp), 3),
            }
        )
        if abs(axial) >= (limit or fa_abort) or lateral_n > (limit or lat_abort):
            raise MotionStopped("force_limit")
        if gap < -0.0045 or abs(initial - travel - gap) > 0.003:
            raise MotionStopped("tracking_error")
        return axial, side, moment, current

    try:
        _entry(adapter, fixture, face, ctrl.encoder_tcp() @ att)
        ctrl.tare(0.20)
        start = ctrl.current_tcp()
        pivot = (start @ att)[:3, 3]
        initial = float((pivot - face[:3, 3]) @ axis) - HALF_HEIGHT_M
        stage = "descent" if rotary else "feed"
        for _ in range(2600):
            fa, flat, torque, measured = feedback()
            lateral = float(np.linalg.norm(flat))
            # Bottomed / seated check: rotary accepts within 2.2 mm of the estimated
            # turntable face; spindle enters Seat12 settle_test only once past the
            # w=6.0 mm short-pin front tips (gap <= 4.5 mm).
            near = -0.004 <= gap <= (0.0022 if rotary else 0.0045)
            if near and fa >= (2.0 if rotary else 2.5):
                streak += 1
                if streak >= 5:
                    if rotary and lateral > 0.25 and lateral < 1.0:
                        # Brief in-place radial/clock compliance before opening jaws
                        # (keep casting center on turntable axis; absorb tangential
                        # contact with clock rotation rather than lateral drift).
                        stage = "rotary_compliance"
                        for _ in range(50):
                            fa_r, flat_r, _, _ = feedback()
                            if np.linalg.norm(flat_r) <= 0.20 or np.linalg.norm(flat_r) >= 2.0:
                                break
                            shift += (float(flat_r @ radial) * radial) * 0.00025 * DT_S
                            clock += math.degrees(0.00045 * float(flat_r @ tangent) / 0.0395) * DT_S
                            travel += 0.00035 * (1.2 - fa_r) * DT_S
                            if (
                                abs(clock) > 6.0
                                or np.linalg.norm(shift) > 0.004
                                or travel > initial + 0.005
                                or travel < -0.005
                            ):
                                raise MotionStopped("compliance_limit")
                            target_r = _rot_about(axis, pivot, clock) @ start
                            rot_r = Rotation.from_rotvec(tilt).as_matrix()
                            target_r[:3, :3] = rot_r @ target_r[:3, :3]
                            target_r[:3, 3] = (
                                pivot + rot_r @ (target_r[:3, 3] - pivot) - axis * travel + shift
                            )
                            if not ctrl.step_to_tcp(target_r):
                                raise MotionStopped("ik_failed")
                    elif not rotary:
                        # Seat12 settle_test: circular lateral dither + 4.2 N axial press
                        # with lateral and RCC tilt compliance to break V-flank stiction
                        # (mu=0.85) without over-compressing pads into spindle_nose.
                        u1 = face[:3, 0]
                        u2 = face[:3, 1]
                        n_settle = 85
                        max_settle_travel = min(initial + 0.0032, travel + 0.0045)
                        settled_streak = 0
                        stage = "settle_test"
                        for k_s in range(n_settle):
                            fa_s, flat_s, tq_s, meas_s = feedback()
                            gap_s = gap
                            # Only allow early-stop after passing the dither peak and
                            # reaching the nose plane so V-flank wedges cannot short-circuit.
                            if (
                                k_s >= 45
                                and gap_s <= 0.0022
                                and fa_s >= 3.3
                                and np.linalg.norm(flat_s) <= 1.2
                            ):
                                settled_streak += 1
                                if settled_streak >= 10:
                                    break
                            else:
                                settled_streak = 0
                            w_env = math.sin(math.pi * (k_s + 1) / n_settle) ** 2
                            ph = 2.0 * math.pi * 2.5 * (k_s + 1) * DT_S
                            # Reduce excitation as the nose bottoms. At small gaps
                            # the short pins can amplify lateral oscillation.
                            w_env *= float(np.clip(gap_s / 0.001, 0.0, 1.0))
                            dither = w_env * 0.00018 * (math.cos(ph) * u1 + math.sin(ph) * u2)
                            shift += flat_s * 0.00035 * DT_S
                            s_up = float(shift @ up_perp)
                            if s_up > 0.0016:
                                shift -= (s_up - 0.0016) * up_perp
                            pc_s = meas_s[:3, 3] - HALF_HEIGHT_M * meas_s[:3, 2]
                            tau_s = (
                                tq_s + np.cross(ft_pos_fn() - pc_s, fa_s * axis + flat_s)
                                if ft_pos_fn is not None
                                else tq_s
                            )
                            tau_ema = 0.85 * tau_ema + 0.15 * (tau_s - axis * (tau_s @ axis))
                            nt_s = float(np.linalg.norm(tau_ema))
                            if nt_s > 0.04:
                                d_rad = min(0.20 * (nt_s - 0.04) * DT_S, math.radians(0.025))
                                tilt += (tau_ema / nt_s) * d_rad
                                if np.linalg.norm(tilt) > math.radians(1.2):
                                    tilt *= math.radians(1.2) / float(np.linalg.norm(tilt))
                            travel = min(
                                max_settle_travel,
                                travel + 0.0010 * (3.6 - fa_s) * DT_S,
                            )
                            if (
                                np.linalg.norm(shift) > 0.0045
                                or travel > initial + 0.005
                                or travel < -0.005
                            ):
                                raise MotionStopped("compliance_limit")
                            target_s = _rot_about(axis, pivot, clock) @ start
                            rot_s = Rotation.from_rotvec(tilt).as_matrix()
                            target_s[:3, :3] = rot_s @ target_s[:3, :3]
                            target_s[:3, 3] = (
                                pivot
                                + rot_s @ (target_s[:3, 3] - pivot)
                                - axis * travel
                                + shift
                                + dither
                            )
                            if not ctrl.step_to_tcp(target_s):
                                raise MotionStopped("ik_failed")
                        # If the front face is still high after dither, continue
                        # compliant axial pressure without any further excitation.
                        # The 4.5 mm entry band is not a release criterion.
                        stage = "face_contact"
                        for _ in range(140):
                            fa_s, flat_s, _, _ = feedback()
                            if gap <= 0.0022:
                                break
                            advance = float(np.clip(0.0006 * (5.0 - fa_s), -0.001, 0.0015)) * DT_S
                            travel += advance
                            correction = 0.00018 * flat_s * DT_S
                            shift += correction
                            if np.linalg.norm(shift) > 0.0045 or travel > max_settle_travel:
                                raise MotionStopped("compliance_limit")
                            target_s = ctrl.current_tcp()
                            target_s[:3, 3] += correction - axis * advance
                            if not ctrl.step_to_tcp(target_s):
                                raise MotionStopped("ik_failed")
                        else:
                            raise MotionStopped("depth_unconfirmed")
                        # Seat12 settle_down: lower along gravity perpendicular to the
                        # spindle axis until the central & short pins carry the casting
                        # (+1.0 N rise in upward support), preventing a drop on release.
                        stage = "settle_down"
                        sup_samples = []
                        fa_d, flat_d = fa, flat
                        for _ in range(15):
                            ctrl.tick()
                            fa_d, flat_d, _, _ = feedback(limit=14.0)
                            sup_samples.append(float((flat_d + fa_d * axis) @ up_perp))
                        sup0 = float(np.mean(sup_samples))
                        moved_down = 0.0
                        sup_streak = 0
                        while moved_down < 0.0026:
                            shift += gd * 0.0010 * DT_S
                            moved_down += 0.0010 * DT_S
                            if fa_d > 1.2 and (gap < 0.002 or fa_d > 5.0):
                                travel += 0.00025 * (1.2 - fa_d) * DT_S
                            if (
                                np.linalg.norm(shift) > 0.0045
                                or travel > initial + 0.005
                                or travel < -0.005
                            ):
                                raise MotionStopped("compliance_limit")
                            target_d = _rot_about(axis, pivot, clock) @ start
                            rot_d = Rotation.from_rotvec(tilt).as_matrix()
                            target_d[:3, :3] = rot_d @ target_d[:3, :3]
                            target_d[:3, 3] = (
                                pivot + rot_d @ (target_d[:3, 3] - pivot) - axis * travel + shift
                            )
                            if not ctrl.step_to_tcp(target_d):
                                raise MotionStopped("ik_failed")
                            fa_d, flat_d, _, _ = feedback(limit=14.0)
                            sup = float((flat_d + fa_d * axis) @ up_perp) - sup0
                            sup_streak = sup_streak + 1 if sup >= 1.0 else 0
                            if sup_streak >= 3:
                                break
                        if sup_streak < 3:
                            raise MotionStopped("support_unconfirmed")
                    if rotary and pin_contact:
                        correction = _rotary_unwind_deg(gap, clock, pin_retries)
                        if correction:
                            # The off-axis pin is engaged. Pivoting about the TCP
                            # instead would sweep the hole sideways across the pin.
                            stage = "pivot_center"
                            fingers = ctrl.current_tcp()
                            origin = (fingers @ att)[:3, 3]
                            pin = origin + radial * 0.0395
                            step_angle = correction / 80
                            for _ in range(80):
                                axial, side, _, _ = feedback()
                                if not -0.004 <= gap <= 0.0022:
                                    raise MotionStopped("depth_unconfirmed")
                                if np.linalg.norm(side) > 4.0 or axial > 5.0:
                                    break
                                fingers = _rot_about(axis, pin, step_angle) @ fingers
                                delta = (fingers @ att)[:3, 3] - origin
                                if (
                                    abs(clock + step_angle) > 6
                                    or np.linalg.norm(shift + delta) > 0.004
                                ):
                                    raise MotionStopped("compliance_limit")
                                if not ctrl.step_to_tcp(fingers):
                                    raise MotionStopped("ik_failed")
                                clock += step_angle
                                pivot_turn += step_angle
                                pivot_shift = delta
                            feedback()
                    # A contact streak initiates compliance, it cannot authorize release.
                    # Resample after the last motion, including on loop exhaustion.
                    stage = "confirm_support"
                    confirmed = 0
                    hold_pose = ctrl.current_tcp()
                    for c_tick in range(120 if rotary else 12):
                        ctrl.tick()
                        axial, side, _, _ = feedback(limit=None if rotary else 14.0)
                        if not -0.004 <= gap <= 0.0022:
                            raise MotionStopped("depth_unconfirmed")
                        support_delta = (
                            axial if rotary else float((side + axial * axis) @ up_perp) - sup0
                        )
                        side_norm = float(np.linalg.norm(side))
                        # Compliance can unload the face. Reacquire support at
                        # <= 1 mm/s, then require consecutive stationary samples.
                        if support_delta >= 1.0 and (not rotary or side_norm <= 2.5):
                            confirmed += 1
                            if confirmed >= 3:
                                break
                            continue
                        confirmed = 0
                        if rotary and support_delta < 1.0 and side_norm <= 2.5:
                            advance = 0.001 * DT_S
                            travel += advance
                            if travel > initial + 0.005:
                                raise MotionStopped("travel_limit")
                            hold_pose[:3, 3] -= axis * advance
                            if not ctrl.step_to_tcp(hold_pose):
                                raise MotionStopped("ik_failed")
                            feedback()
                        elif rotary and c_tick >= 15 and support_delta >= 1.0 and 2.5 < side_norm < 7.5:
                            # Relieve residual lateral pin/face preload only after clean
                            # stationary confirmation has failed to settle on its own.
                            lat_step = side * 0.00040 * DT_S
                            shift += lat_step
                            hold_pose[:3, 3] += lat_step
                            if axial > 6.0 and gap <= 0.0010:
                                relief = min(0.0005 * (axial - 3.5), 0.0012) * DT_S
                                travel -= relief
                                hold_pose[:3, 3] += axis * relief
                            if np.linalg.norm(shift) > 0.0045 or travel < -0.005:
                                raise MotionStopped("compliance_limit")
                            if not ctrl.step_to_tcp(hold_pose):
                                raise MotionStopped("ik_failed")
                            feedback()
                    else:
                        raise MotionStopped("support_unconfirmed")
                    bottomed = True
                    break
                ctrl.tick()
                continue
            streak = 0
            # Use the measured lateral reaction for centering. Axial feed
            # reverses above the light preload, including during a pin search.
            if gap < best_gap - 0.00008:
                best_gap = gap
                stalled = 0
            else:
                stalled += 1
            probing = backoff <= 0 and np.linalg.norm(nudge) <= 1e-7 and abs(turn_left) < 1e-6
            if (
                rotary
                and probing
                and 0.009 < gap <= 0.015
                and (lateral > 1.8 or (fa > 2.2 and stalled > 15) or (fa >= 1.0 and stalled > 45))
            ):
                # Unload the eccentric pin cleanly (1.2 mm) before rotating so
                # arm droop does not drag the casting across the pin tip.
                if pin_retries >= 5:
                    raise MotionStopped("pin_blocked")
                pin_contact = True
                pin_retries += 1
                stage = "pin_recenter"
                if lateral > 0.5 and not (pin_retries >= 3 and gap > 0.012):
                    parts = np.array([flat @ radial, flat @ tangent]) / lateral
                    pin_gain[parts * previous < 0] *= 0.5
                    previous = parts
                    nudge = radial * (parts[0] * pin_gain[0])
                    turn_left = parts[1] * pin_gain[1]
                else:
                    nxt = next(search, None)
                    if nxt is None:
                        raise MotionStopped("pin_blocked")
                    nudge = np.zeros(3)
                    turn_left = nxt - clock
                backoff = 0.0012
                vel = 0.0
                stalled = 0
            if rotary and probing and gap > 0.015 and (fa > 1.2 or lateral > 1.8):
                if pilot_retries >= 3:
                    raise MotionStopped("pilot_blocked")
                pilot_retries += 1
                stage = "pilot_recenter"
                backoff = 0.002
                vel = 0.0
                direction = flat / lateral if lateral > 0.35 else face[:3, (pilot_retries - 1) % 2]
                nudge = 0.0008 * direction
            if not rotary and probing and gap > 0.022 and (fa > 2.2 or lateral > 2.5):
                if pilot_retries >= 4:
                    raise MotionStopped("pilot_blocked")
                pilot_retries += 1
                stage = "pilot_recenter"
                backoff = 0.003
                vel = 0.0
                direction = flat / lateral if lateral > 0.35 else face[:3, (pilot_retries - 1) % 2]
                nudge = 0.0008 * direction
            if (
                not rotary
                and probing
                and 0.0045 < gap <= 0.0105
                and (fa >= 2.2 or lateral >= 2.5 or (stalled > 25 and fa >= 1.4))
            ):
                # Flat-ended spindle_short_pin_1/2 protrude 6.0 mm at v=+21.64 mm
                # beneath the casting's V-roof. Unload 2 mm and lift slightly along
                # +up_perp (within the 1.865 mm bore play) + lateral reaction so the
                # V-roof clears the 6 mm pin tips before settle_down lowers onto them.
                if pin_retries >= 5:
                    raise MotionStopped("pin_blocked")
                pin_contact = True
                pin_retries += 1
                stage = "pin_recenter"
                backoff = 0.0020
                vel = 0.0
                stalled = 0
                cur_up = float(shift @ up_perp)
                lift_step = max(0.0, min(0.0007, 0.0016 - cur_up))
                lat_nudge = np.zeros(3)
                if lateral > 0.5:
                    flat_u = float(flat @ face[:3, 0]) * face[:3, 0]
                    if np.linalg.norm(flat_u) > 0.2:
                        lat_nudge = 0.0006 * (flat_u / float(np.linalg.norm(flat_u)))
                if pin_retries >= 2 and np.linalg.norm(lat_nudge) < 1e-5:
                    lat_nudge = ((-1.0) ** pin_retries) * 0.0007 * face[:3, 0]
                nudge = lift_step * up_perp + lat_nudge
                turn_left = 0.0 if pin_retries < 3 else ((-1.0) ** pin_retries) * 0.8
            if backoff > 0:
                # Unload the pilot/pin before the small XY/clock correction.
                retract = min(0.00008, backoff)
                travel -= retract
                backoff -= retract
                if backoff <= 0:
                    stage = "pin_shift" if stage == "pin_recenter" else "pilot_shift"
            elif not probing:
                delta_clock = float(np.clip(turn_left, -0.025, 0.025))
                clock += delta_clock
                turn_left -= delta_clock
                if not rotary and lateral > 6.0 and np.linalg.norm(nudge) > 1e-7:
                    # Stop pushing into the central-pin bore wall during pin_shift.
                    f_hat = flat / lateral
                    into_wall = float(nudge @ f_hat)
                    if into_wall < 0.0:
                        nudge = nudge - into_wall * f_hat
                delta = nudge * min(1.0, 0.00004 / max(np.linalg.norm(nudge), 1e-9))
                shift += delta
                nudge -= delta
                stalled = 0
            else:
                if rotary and gap <= 0.015:
                    if fa >= 1.0 or lateral > 1.0:
                        stage = "pin_search"
                        pin_contact = True
                    if lateral > 0.35:
                        # Keep casting centered on the turntable axis: absorb
                        # radial error with shift and tangential error with clock.
                        shift += (float(flat @ radial) * radial) * 0.00018 * DT_S
                        if pin_contact:
                            clock += math.degrees(0.00050 * float(flat @ tangent) / 0.0395) * DT_S
                elif lateral > 0.35:
                    shift += flat * 0.00032 * DT_S
                    if not rotary:
                        # Keep upward drift inside the 1.865 mm bore radial play so
                        # the casting never jams the central pin while clearing short pins.
                        s_up = float(shift @ up_perp)
                        if s_up > 0.0016:
                            shift -= (s_up - 0.0016) * up_perp
                if not rotary and gap <= 0.032 and (fa > 0.8 or lateral > 0.8):
                    # Remote-centre compliance about the casting rear-face centre
                    # (active only once in contact with the spindle pin/flanks).
                    pc = measured[:3, 3] - HALF_HEIGHT_M * measured[:3, 2]
                    if ft_pos_fn is not None:
                        p_ft = ft_pos_fn()
                        tau_rcc = torque + np.cross(p_ft - pc, fa * axis + flat)
                    else:
                        tau_rcc = torque
                    tau_perp = tau_rcc - axis * (tau_rcc @ axis)
                    tau_ema = 0.9 * tau_ema + 0.1 * tau_perp
                    nt = float(np.linalg.norm(tau_ema))
                    if nt > 0.04:
                        d_rad = min(0.18 * (nt - 0.04) * DT_S, math.radians(0.02))
                        tilt += (tau_ema / nt) * d_rad
                    if np.linalg.norm(tilt) > math.radians(2.0):
                        tilt *= math.radians(2.0) / float(np.linalg.norm(tilt))
                speed = (
                    (0.012 if gap > 0.016 else 0.0020)
                    if rotary
                    else (0.020 if gap > 0.014 else 0.0045)
                )
                if rotary and pin_contact and gap <= 0.015:
                    speed = min(speed, 0.0008)
                if gap <= (0.005 if rotary else 0.004):
                    speed = 0.0010
                if rotary and (fa > 0.65 or lateral > 0.8):
                    speed = min(speed, 0.00045)
                elif not rotary and (fa > 1.8 or lateral > 1.8):
                    speed = min(speed, 0.0012)
                vel = min(speed, vel + 0.05 * DT_S)
                preload = 1.4 if rotary and gap > 0.004 else (2.4 if rotary else 3.2)
                # Hold axial feed during heavy side-wall contact so lateral/clock
                # compliance clears the cone/flank without spiking into force_limit.
                if lateral <= 2.5:
                    travel += min(vel, 0.00055 * (preload - fa) if fa > 1.0 else vel) * DT_S
                else:
                    vel = 0.0
            if abs(clock) > 6.0:
                raise MotionStopped("angle_limit")
            if np.linalg.norm(shift) > 0.004:
                raise MotionStopped("lateral_limit")
            if travel > initial + 0.005 or travel < -0.005:
                raise MotionStopped("travel_limit")
            target = _rot_about(axis, pivot, clock) @ start
            rotation = Rotation.from_rotvec(tilt).as_matrix()
            target[:3, :3] = rotation @ target[:3, :3]
            target[:3, 3] = pivot + rotation @ (target[:3, 3] - pivot) - axis * travel + shift
            if not ctrl.step_to_tcp(target):
                raise MotionStopped("ik_failed")
        if not bottomed:
            raise MotionStopped("depth_unconfirmed")
        stage = "supported"
        if release:
            from .adapter import CONTROL_PERIOD_S, JAW_RAMP_TIMEOUT_S

            stage = "release"
            withdraw_mps = 0.03 if rotary else 0.045
            _budget(
                recorder,
                math.ceil(JAW_RAMP_TIMEOUT_S / CONTROL_PERIOD_S)
                + math.ceil((0.25 + withdraw_m / withdraw_mps) / CONTROL_PERIOD_S)
                + 2,
            )
            result = adapter.set_gripper(1.0)
            if recorder is not None:
                recorder.step_count += result.steps_executed
            released = adapter.get_robot_state().gripper_positions["primary"] >= 0.95
            if not result.ok or not released:
                raise MotionStopped("release_failed")
            stage = "withdraw"
            for k in range(25):
                ctrl.tick()
                if k % 5 == 0:
                    axial, side, _ = ctrl.env_wrench(axis)
                    post_release.append(
                        {
                            "tick": ctrl.ticks,
                            "axial_N": round(axial, 3),
                            "lateral_N": round(float(np.linalg.norm(side)), 3),
                        }
                    )
            target = ctrl.current_tcp()
            target[:3, 3] += axis * withdraw_m
            if (
                not ctrl.move_linear(target, speed_mps=withdraw_mps)
                or np.linalg.norm(ctrl.encoder_tcp()[:3, 3] - target[:3, 3]) > 0.003
            ):
                raise MotionStopped("withdraw_failed")
    except MotionStopped as exc:
        reason = str(exc)
    return {
        "ok": reason is None,
        "reason": reason,
        "stage": stage,
        "released": bool(released),
        "bottomed": bottomed,
        "support_delta_N": None if support_delta is None else round(support_delta, 3),
        "contact_samples": list(samples),
        "after_open": post_release,
        "pin_contact_detected": pin_contact,
        "clock_turn_deg": round(clock, 3),
        "pin_pivot_deg": round(pivot_turn, 3),
        "remaining_clearance_mm": None if gap is None else round(gap * 1000, 3),
        "pilot_retries": pilot_retries,
        "pin_retries": pin_retries,
        "lateral_shift_mm": ((shift + pivot_shift) * 1000).round(3).tolist(),
        "travel_mm": round(travel * 1000, 3),
        "peak_force_N": round(ctrl.peak_force_N, 3),
        "ticks": ctrl.ticks,
    }


def force_guided_rotary_seat(
    adapter, rotary_pose, tcp_from_part, *, release=True, withdraw_m=0.040, recorder=None
):
    return _seat(adapter, rotary_pose, tcp_from_part, "rotary", release, withdraw_m, recorder)


def force_guided_spindle_insert(
    adapter, spindle_pose, tcp_from_part, *, release=True, withdraw_m=0.045, recorder=None
):
    return _seat(adapter, spindle_pose, tcp_from_part, "spindle", release, withdraw_m, recorder)


def place_on_desk(adapter, target, att, *, recorder=None):
    """Lower onto the original footprint and open only on sustained desk support."""
    from .adapter import CONTROL_PERIOD_S, JAW_RAMP_TIMEOUT_S

    ctrl = ForceLoopController(adapter)
    ctrl.recorder = recorder
    axis = target[:3, 2]
    released = False
    samples = []
    try:
        error = np.linalg.inv(target) @ ctrl.encoder_tcp() @ att
        if (
            axis[2] < 0.995
            or np.linalg.norm(error[:2, 3]) > 0.005
            or not 0.010 <= error[2, 3] <= 0.025
            or np.linalg.norm(Rotation.from_matrix(error[:3, :3]).as_rotvec()) > 0.08
        ):
            raise MotionStopped("outside_entry")
        if not _held(adapter):
            raise MotionStopped("no_grasp")
        # Let the approach decelerate before recording the suspended load.
        for _ in range(15):
            ctrl.tick()
        ctrl.tare()
        start = ctrl.current_tcp()
        pivot = (start @ att)[:3, 3]
        initial = float(((ctrl.encoder_tcp() @ att)[:3, 3] - target[:3, 3]) @ axis)
        travel = 0.0
        shift = np.zeros(3)
        tilt = np.zeros(3)
        tau_ema = np.zeros(3)
        streak = 0
        level_ticks = 0
        ft_pos_fn = getattr(ctrl, "ft_position", None)
        for _ in range(1000):
            meas = ctrl.encoder_tcp() @ att
            gap = float((meas[:3, 3] - target[:3, 3]) @ axis)
            fa, side, moment = ctrl.env_wrench(axis)
            if not np.isfinite(np.r_[gap, fa, side, moment]).all():
                raise MotionStopped("invalid_feedback")
            if not _held(adapter):
                raise MotionStopped("grasp_lost")
            lat_mag = float(np.linalg.norm(side))
            samples.append([round(gap * 1000, 3), round(fa, 3), round(lat_mag, 3)])
            if abs(fa) >= 10 or lat_mag > 5:
                raise MotionStopped("force_limit")
            if gap < -0.003 or travel > 0.026:
                raise MotionStopped("depth_unconfirmed")
            if abs(initial - travel - gap) > 0.0035:
                raise MotionStopped("tracking_error")
            pc = meas[:3, 3] - HALF_HEIGHT_M * axis
            tau = (
                moment + np.cross(ft_pos_fn() - pc, fa * axis + side)
                if ft_pos_fn is not None
                else moment
            )
            tau_perp = tau - axis * float(tau @ axis)
            tau_ema = 0.75 * tau_ema + 0.25 * tau_perp
            nt = float(np.linalg.norm(tau_ema))
            if fa >= 2:
                if gap > 0.0025:
                    # A tilted rim can touch 2.5–6.5 mm early with a clear tipping moment.
                    # Level compliantly before declaring a rigid early obstruction;
                    # reject immediately when flat/high or if leveling exhausts its budget.
                    if gap > 0.0065 or nt <= 0.015 or level_ticks >= 90:
                        raise MotionStopped("early_contact")
                    level_ticks += 1
                    d_rad = min(0.25 * (nt - 0.015) * DT_S, math.radians(0.04))
                    tilt += (tau_ema / nt) * d_rad
                    tilt_norm = float(np.linalg.norm(tilt))
                    if tilt_norm > math.radians(3.0):
                        tilt *= math.radians(3.0) / tilt_norm
                    shift += side * 0.0005 * DT_S
                    shift_norm = float(np.linalg.norm(shift))
                    if shift_norm > 0.0035:
                        shift *= 0.0035 / shift_norm
                    if fa > 3.5:
                        travel = max(0.0, travel - 0.0004 * DT_S)
                    rot_t = Rotation.from_rotvec(tilt).as_matrix()
                    pose = start.copy()
                    pose[:3, :3] = rot_t @ start[:3, :3]
                    pose[:3, 3] = pivot + rot_t @ (start[:3, 3] - pivot) - axis * travel + shift
                    if not ctrl.step_to_tcp(pose):
                        raise MotionStopped("ik_failed")
                    continue
                streak += 1
                if streak >= 5:
                    break
                # Absorb residual lateral load while confirming sustained support.
                if lat_mag > 0.4:
                    shift += side * 0.0004 * DT_S
                    shift_norm = float(np.linalg.norm(shift))
                    if shift_norm > 0.0035:
                        shift *= 0.0035 / shift_norm
                    rot_t = Rotation.from_rotvec(tilt).as_matrix()
                    pose = start.copy()
                    pose[:3, :3] = rot_t @ start[:3, :3]
                    pose[:3, 3] = pivot + rot_t @ (start[:3, 3] - pivot) - axis * travel + shift
                    if not ctrl.step_to_tcp(pose):
                        raise MotionStopped("ik_failed")
                    continue
                ctrl.tick()
                continue
            streak = 0
            if fa >= 0.4:
                shift += side * 0.0004 * DT_S
                shift_norm = float(np.linalg.norm(shift))
                if shift_norm > 0.0035:
                    shift *= 0.0035 / shift_norm
                if nt > 0.02:
                    d_rad = min(0.22 * (nt - 0.02) * DT_S, math.radians(0.03))
                    tilt += (tau_ema / nt) * d_rad
                    tilt_norm = float(np.linalg.norm(tilt))
                    if tilt_norm > math.radians(3.0):
                        tilt *= math.radians(3.0) / tilt_norm
            speed = 0.014 if gap > 0.004 else 0.0025
            if gap < 0.0015 or fa > 0.8:
                speed = 0.0005
            travel += DT_S * speed
            rot_t = Rotation.from_rotvec(tilt).as_matrix()
            pose = start.copy()
            pose[:3, :3] = rot_t @ start[:3, :3]
            pose[:3, 3] = pivot + rot_t @ (start[:3, 3] - pivot) - axis * travel + shift
            if not ctrl.step_to_tcp(pose):
                raise MotionStopped("ik_failed")
        else:
            raise MotionStopped("support_unconfirmed")
        _budget(recorder, math.ceil((JAW_RAMP_TIMEOUT_S + 1.8) / CONTROL_PERIOD_S) + 2)
        reply = adapter.set_gripper(1.0)
        if recorder is not None:
            recorder.step_count += reply.steps_executed
        released = adapter.get_robot_state().gripper_positions["primary"] >= 0.95
        if not released or not reply.ok:
            raise MotionStopped("release_failed")
        retreat = ctrl.current_tcp()
        retreat[:3, 3] += axis * 0.065
        if not ctrl.move_linear(retreat, speed_mps=0.04):
            raise MotionStopped("withdraw_failed")
    except MotionStopped as exc:
        return {
            "ok": False,
            "reason": str(exc),
            "released": bool(released),
            "samples": samples[-8:],
        }
    return {"ok": True, "released": True, "samples": samples[-8:]}
