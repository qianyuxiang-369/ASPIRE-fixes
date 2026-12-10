"""mink inverse kinematics for the S2 tabletop station (left arm + optionally the lifter).

The plant's compiled MuJoCo model is the authoritative kinematic scene (station placed by
the case layout, robot at the base-frame origin; ``chassis_drive`` moves the station, never
the robot, so the model frame stays the robot base frame).

Free joints: the left arm's seven ``s2_L_*`` joints (always) and, for stance planning only,
the three ``lifter_pitch_*`` joints (``free_lifter=True``). Every other joint -- workpiece
free joint, waist, head, right arm, pneumatic mechanism -- is velocity-frozen at its
current value, so a solved configuration can be commanded as "seven arm targets (+ three
lifter targets)" without silently moving anything else.

mink 1.4 has no ``Configuration.lock_joints``; freezing uses ``VelocityLimit`` with a zero
velocity bound (verified: non-arm qpos drift ~1e-16 per solve).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

from cap_harness.contracts import IKResult, Pose, RobotState
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.geometry import matrix_to_pose
from cap_harness.tabletop_s2.codec import LEFT_JOINT_NAMES

LIFTER_JOINT_NAMES = (
    "lifter_pitch_1_joint",
    "lifter_pitch_2_joint",
    "lifter_pitch_3_joint",
)
LIFTER_COMMAND_LIMIT_RAD = np.deg2rad(29.5)
TCP_SITE = "pneumatic_grasp_tcp"
DEFAULT_POSITION_TOL_M = 2e-3
DEFAULT_ROTATION_TOL_RAD = np.deg2rad(3.0)
PROVIDER_TOLERANCE_M = 0.01


def quaternion_wxyz_from_matrix(rotation: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    xyzw = Rotation.from_matrix(np.asarray(rotation, dtype=np.float64)).as_quat()
    quat = np.roll(xyzw, 1)
    return quat / np.linalg.norm(quat)


def wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass
class IKOutcome:
    ok: bool
    joint_positions: np.ndarray  # the solved free joints (7, or 10 with the lifter)
    position_error_m: float
    rotation_error_rad: float
    iterations: int
    range_violations: dict[str, float] = field(default_factory=dict)


class TabletopS2Kinematics:
    """Pose IK over one compiled tabletop model (MuJoCo + mink, in-process)."""

    def __init__(
        self,
        model: Any,
        *,
        position_cost: float = 1.0,
        orientation_cost: float = 1.0,
        lm_damping: float = 1.0,
        solver: str = "daqp",
        damping: float = 1e-3,
        control_dt: float = 0.01,
    ) -> None:
        import mujoco
        import mink
        from mink.limits import ConfigurationLimit, VelocityLimit

        self._mj = mujoco
        self._mink = mink
        self._ConfigurationLimit = ConfigurationLimit
        self._VelocityLimit = VelocityLimit
        self.model = model
        self.position_cost = float(position_cost)
        self.orientation_cost = float(orientation_cost)
        self.lm_damping = float(lm_damping)
        self.solver = solver
        self.damping = float(damping)
        self.control_dt = float(control_dt)

        names = [model.joint(i).name for i in range(model.njnt)]
        if not set(LEFT_JOINT_NAMES) <= set(names):
            missing = sorted(set(LEFT_JOINT_NAMES) - set(names))
            raise ValueError(f"model is missing left-arm joints: {missing}")
        self.joint_names = names
        self._freeze = [n for n in names if n not in LEFT_JOINT_NAMES and n != "workpiece_free"]
        # Two freeze sets: arm-only (7-DoF) and arm+lifter (10-DoF, fixed-robot planning).
        self._velocity_limit = VelocityLimit(model, {n: 0.0 for n in self._freeze})
        self._freeze_full = [
            n for n in names
            if n not in LEFT_JOINT_NAMES and n not in LIFTER_JOINT_NAMES and n != "workpiece_free"
        ]
        self._velocity_limit_full = VelocityLimit(model, {n: 0.0 for n in self._freeze_full})
        self._configuration_limit = ConfigurationLimit(model)
        self._qpos_adr = {n: model.joint(n).qposadr[0] for n in names}

    # ------------------------------------------------------------------ kinematics
    def tcp_pose(self, qpos: np.ndarray) -> np.ndarray:
        """4x4 TCP pose in the model (base) frame for a full qpos vector."""
        d = self._mj.MjData(self.model)
        d.qpos[:] = np.asarray(qpos, dtype=np.float64)
        self._mj.mj_forward(self.model, d)
        site = d.site(TCP_SITE)
        T = np.eye(4)
        T[:3, :3] = site.xmat.reshape(3, 3)
        T[:3, 3] = site.xpos
        return T

    def solve(
        self,
        position: Iterable[float],
        rotation: np.ndarray,
        *,
        seed_qpos: np.ndarray,
        free_lifter: bool = False,
        max_iters: int = 400,
        position_tol_m: float = DEFAULT_POSITION_TOL_M,
        rotation_tol_rad: float = DEFAULT_ROTATION_TOL_RAD,
        range_tolerance_rad: float = 0.02,
    ) -> IKOutcome:
        """Solve the TCP pose; returns the free-joint vector (7, or 10 with the lifter).

        The installed arm posture sits close to the shoulder-roll / elbow limits, where
        the configuration-limit QP can be numerically infeasible; that case falls back
        to the velocity-only problem and the joint ranges are validated on the result.
        """
        model = self.model
        mink = self._mink
        target_position = np.asarray(position, dtype=np.float64).reshape(3)
        target_rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        target = mink.SE3.from_rotation_and_translation(
            mink.SO3(wxyz=quaternion_wxyz_from_matrix(target_rotation)), target_position
        )
        task = mink.FrameTask(
            TCP_SITE,
            "site",
            position_cost=self.position_cost,
            orientation_cost=self.orientation_cost,
            lm_damping=self.lm_damping,
        )
        task.set_target(target)
        seed = np.asarray(seed_qpos, dtype=np.float64).copy()
        joint_names = list(LEFT_JOINT_NAMES) + (list(LIFTER_JOINT_NAMES) if free_lifter else [])

        def iterate(limits):
            config = mink.Configuration(model)
            # NOTE: mink's Configuration.q is a read-only copy; the supported way to
            # initialize is update(q), which writes data.qpos and runs FK.
            config.update(seed)
            it = 0
            for it in range(max_iters):
                velocity = mink.solve_ik(
                    config, [task], self.control_dt, self.solver, self.damping, limits=limits
                )
                config.integrate_inplace(velocity, self.control_dt)
                # Active-set style projection: clamp the free joints back into their ranges
                # every step. (A frozen joint parked outside its range would make the
                # range-constraint QP infeasible, so limits are enforced here instead.)
                q = config.q.copy()
                for name in joint_names:
                    lo, hi = model.jnt_range[model.joint(name).id]
                    adr = self._qpos_adr[name]
                    q[adr] = float(np.clip(q[adr], lo, hi))
                config.update(q)
                error = task.compute_error(config)
                if float(np.linalg.norm(error)) < 1e-4:
                    break
            error = task.compute_error(config)
            return config, float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:])), it + 1

        velocity_limit = self._velocity_limit_full if free_lifter else self._velocity_limit
        config, pos_err, rot_err, iterations = iterate([velocity_limit])

        q = np.array([config.q[self._qpos_adr[n]] for n in joint_names], dtype=np.float64)
        in_range = True
        violations: dict[str, float] = {}
        for name, value in zip(joint_names, q):
            lo, hi = model.jnt_range[model.joint(name).id]
            # The installed posture rides the shoulder-roll/elbow limits; allow a small
            # excursion that the actuator ctrlrange clamp can absorb at execution time.
            if value < lo - range_tolerance_rad or value > hi + range_tolerance_rad:
                in_range = False
                violations[name] = round(float(value - (lo if value < lo else hi)), 4)
        ok = pos_err <= position_tol_m and rot_err <= rotation_tol_rad and in_range
        return IKOutcome(ok=ok, joint_positions=q, position_error_m=pos_err,
                         rotation_error_rad=rot_err, iterations=iterations,
                         range_violations=violations)


class TabletopS2IKProvider:
    """Harness ``IKProvider`` seam over :class:`TabletopS2Kinematics` (left arm only)."""

    def __init__(
        self, kinematics: TabletopS2Kinematics, *,
        encoder_qpos: Callable[[], np.ndarray] | None = None,
        tolerance_m: float = PROVIDER_TOLERANCE_M,
    ) -> None:
        self._kin = kinematics
        self._tolerance_m = float(tolerance_m)
        self._encoder_qpos = encoder_qpos

    def solve_ik(
        self,
        target_pose: Pose,
        robot_state: RobotState,
        *,
        arm: str = "primary",
    ) -> IKResult:
        try:
            seed = np.asarray(robot_state.joint_positions["primary"], dtype=np.float64).reshape(7)
        except (KeyError, TypeError, ValueError) as exc:
            return IKResult(
                ok=False,
                arm=arm,
                embodiment=robot_state.embodiment,
                error=ApiError(ErrorCode.INVALID_REQUEST, f"robot state lacks a primary 7-joint arm: {exc}"),
            )
        if getattr(target_pose, "frame", None) not in (None, "base_link"):
            return IKResult(
                ok=False,
                arm=arm,
                embodiment=robot_state.embodiment,
                error=ApiError(
                    ErrorCode.INVALID_REQUEST,
                    f"tabletop_s2 IK expects base_link poses, got frame {target_pose.frame!r}",
                ),
            )
        from scipy.spatial.transform import Rotation

        rotation = Rotation.from_quat(np.roll(np.asarray(target_pose.quaternion_wxyz, float), -1)).as_matrix()
        # Seed the full model state from the adapter's measured joints; the other joints
        # are frozen at their model values (the caller keeps them via move_torso etc.).
        model = self._kin.model
        qpos = (model.key("installed").qpos.copy() if self._encoder_qpos is None
                else self._encoder_qpos())
        for name, value in zip(LEFT_JOINT_NAMES, seed):
            qpos[self._kin._qpos_adr[name]] = value
        try:
            outcome = self._kin.solve(
                np.asarray(target_pose.position, float), rotation, seed_qpos=qpos
            )
        except Exception as exc:  # noqa: BLE001 - provider boundary reports typed errors
            return IKResult(
                ok=False,
                arm=arm,
                embodiment=robot_state.embodiment,
                error=ApiError(ErrorCode.IK_FAILED, f"mink IK failed: {exc}"),
            )
        # Forward-kinematics verification against the requested pose.
        full = qpos.copy()
        for name, value in zip(LEFT_JOINT_NAMES, outcome.joint_positions):
            full[self._kin._qpos_adr[name]] = value
        actual = self._kin.tcp_pose(full)
        fk_err = float(np.linalg.norm(actual[:3, 3] - np.asarray(target_pose.position, float)))
        if not outcome.ok or fk_err > self._tolerance_m:
            return IKResult(
                ok=False,
                arm=arm,
                embodiment=robot_state.embodiment,
                error=ApiError(
                    ErrorCode.IK_FAILED,
                    f"no configuration within {self._tolerance_m:.3f} m (FK error {fk_err:.4f} m)",
                ),
                diagnostics={
                    "position_error_m": outcome.position_error_m,
                    "fk_error_m": fk_err,
                    "rotation_error_rad": outcome.rotation_error_rad,
                    "iterations": outcome.iterations,
                },
            )
        return IKResult(
            ok=True,
            joint_positions=outcome.joint_positions.astype(np.float64),
            arm=arm,
            embodiment=robot_state.embodiment,
            diagnostics={
                "position_error_m": outcome.position_error_m,
                "fk_error_m": fk_err,
                "rotation_error_rad": outcome.rotation_error_rad,
                "iterations": outcome.iterations,
            },
        )
