"""In-process cuRobo v2 planning for RoboDojo's dual x5 arms.

Reuses the benchmark's own planner wrapper (``env/planner_manager/curobo_planner.py``)
and the calibrated ``Assets/Robots/x5/curobo.yml`` instead of the HTTP cuRobo
service, which has no x5 model. The planner interpolates trajectories at the
simulation dt (0.004 s); this module resamples them to the adapter's control
period (25 Hz) so exactly one waypoint executes per control tick.

Frame convention: poses are ``BASE_FRAME`` (= env 0 origin), the same frame the
planner's ``real_robot_pose`` (``robot.entity_origin_pose``) lives in. The x5
``delta_matrix`` is identity, so link6 end-effector poses and cuRobo tool poses
coincide and ``Pose`` inputs pass through unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from cap_harness.contracts import (
    IKResult,
    PlanResult,
    Pose,
    RobotState,
    SynchronizedPlanResult,
    SynchronizedTrajectory,
    Trajectory,
)
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.robodojo.codec import ROBODOJO_TO_ARMS

PLANNER_NAME = "curobo_robodojo"
PLANNER_ORIGIN_POSE = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
TABLE_HEIGHT_M = 0.74


def resample_waypoints(
    waypoints: np.ndarray,
    *,
    source_dt: float,
    target_dt: float,
) -> np.ndarray:
    """Linearly resample a joint trajectory from the planner grid onto control ticks.

    cuRobo interpolates at the simulation dt; execution ticks at the adapter
    control period. Times beyond the source horizon clamp to the final waypoint
    so the goal pose is preserved exactly.
    """
    positions = np.asarray(waypoints, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[0] == 0:
        raise ValueError("waypoints must be a non-empty (N, D) array")
    if positions.shape[0] == 1 or source_dt <= 0.0 or target_dt <= 0.0:
        return np.array(positions, copy=True)
    duration = (positions.shape[0] - 1) * float(source_dt)
    count = max(1, int(round(duration / float(target_dt))) + 1)
    source_times = np.arange(positions.shape[0], dtype=np.float64) * float(source_dt)
    target_times = np.clip(
        np.arange(count, dtype=np.float64) * float(target_dt), 0.0, duration
    )
    columns = [
        np.interp(target_times, source_times, positions[:, column])
        for column in range(positions.shape[1])
    ]
    return np.stack(columns, axis=1)


class RoboDojoPlanner:
    """Provider implementation over the benchmark's per-arm cuRobo v2 wrapper.

    One ``CuroboPlanner`` serves both target arms, exactly as ``RobotManager``
    does: the arm-specific base pose is supplied per call through
    ``real_robot_pose`` rather than baked into the planner.
    """

    def __init__(self, adapter: Any, *, planner_factory: Any | None = None) -> None:
        self._adapter = adapter
        self._planner_factory = planner_factory
        self._planner: Any | None = None
        self._robots: dict[str, Any] = {}
        self._interpolation_dt: float | None = None

    # ------------------------------------------------------------------ setup
    @property
    def control_period_s(self) -> float:
        return float(self._adapter.control_period_s)

    def _ensure_planner(self) -> tuple[Any, dict[str, Any], float]:
        if self._planner is not None and self._interpolation_dt is not None:
            return self._planner, self._robots, self._interpolation_dt
        env = self._adapter.native_env
        robots: dict[str, Any] = {}
        for robot in env.robot_manager.robot_list:
            if getattr(robot, "type", None) != "target":
                continue
            robots[ROBODOJO_TO_ARMS[str(robot.arm_name)]] = robot
        if not robots:
            raise RuntimeError("RoboDojo scene has no target arms to plan for")
        first = next(iter(robots.values()))
        if self._planner_factory is not None:
            planner = self._planner_factory(first)
        else:
            # Reuse the benchmark's wrapper without importing a second copy.
            from env.planner_manager.curobo_planner import CuroboPlanner

            planner = CuroboPlanner(
                robot_origin_pose=list(PLANNER_ORIGIN_POSE),
                active_joints_name=list(first.arm_joints_name),
                all_joints=list(first.arm_joints_name),
                dt=float(env.dt),
                yml_path=first.curobo_yml_path,
                table_height=TABLE_HEIGHT_M - float(first.entity_origin_pose[2]),
            )
        self._planner = planner
        self._robots = robots
        self._interpolation_dt = float(env.dt)
        return planner, robots, self._interpolation_dt

    # ------------------------------------------------------------- validation
    def _arm_robot(self, arm: str, robot_state: RobotState) -> tuple[Any | None, ApiError | None]:
        if not isinstance(robot_state, RobotState):
            return None, ApiError(ErrorCode.INVALID_REQUEST, "robot_state is invalid")
        if arm not in self._adapter.arms:
            return None, ApiError(ErrorCode.NOT_FOUND, f"unknown arm {arm!r}")
        try:
            _, robots, _ = self._ensure_planner()
        except Exception as exc:
            return None, ApiError(
                ErrorCode.ADAPTER_FAILED,
                f"planner setup failed: {type(exc).__name__}: {exc}",
                details={"provider": PLANNER_NAME},
            )
        robot = robots.get(arm)
        if robot is None:
            return None, ApiError(ErrorCode.NOT_FOUND, f"arm {arm!r} has no target robot")
        return robot, None

    @staticmethod
    def _pose_error(robot_state: RobotState, pose: Pose) -> ApiError | None:
        if pose.frame != robot_state.base_frame:
            return ApiError(
                ErrorCode.INVALID_REQUEST,
                f"target pose frame {pose.frame!r} does not match base frame "
                f"{robot_state.base_frame!r}",
            )
        return None

    @staticmethod
    def _pose_vector(pose: Pose) -> list[float]:
        return [float(value) for value in pose.position] + [
            float(value) for value in pose.quaternion_wxyz
        ]

    # ------------------------------------------------------------------- IK
    def solve_ik(
        self, target_pose: Pose, robot_state: RobotState, *, arm: str = "primary"
    ) -> IKResult:
        robot, error = self._arm_robot(arm, robot_state)
        if error is not None:
            return IKResult(ok=False, arm=arm, error=error, embodiment=_embodiment(robot_state))
        assert robot is not None
        error = self._pose_error(robot_state, target_pose)
        if error is not None:
            return IKResult(ok=False, arm=arm, error=error, embodiment=_embodiment(robot_state))
        planner, _, _ = self._ensure_planner()
        try:
            result = planner.solve_ik_to_joint(
                np.asarray(robot_state.joint_positions[arm], dtype=np.float64),
                self._pose_vector(target_pose),
                real_robot_pose=list(robot.entity_origin_pose),
            )
        except Exception as exc:
            return IKResult(
                ok=False,
                arm=arm,
                embodiment=_embodiment(robot_state),
                error=ApiError(
                    ErrorCode.IK_FAILED,
                    f"cuRobo IK failed: {type(exc).__name__}: {exc}",
                    details={"provider": PLANNER_NAME},
                ),
            )
        if result.get("status") != "Success":
            return IKResult(
                ok=False,
                arm=arm,
                embodiment=_embodiment(robot_state),
                error=ApiError(ErrorCode.IK_FAILED, "no IK solution", details={"provider": PLANNER_NAME}),
            )
        joints = np.asarray(result["joint_value"], dtype=np.float64).reshape(-1)
        return IKResult(
            ok=True,
            joint_positions=joints,
            arm=arm,
            embodiment=_embodiment(robot_state),
            diagnostics={"provider": PLANNER_NAME, "collision_aware": True},
        )

    # -------------------------------------------------------- pose planning
    def _pose_waypoints(
        self, robot_state: RobotState, pose: Pose, arm: str
    ) -> tuple[np.ndarray | None, ApiError | None]:
        robot, error = self._arm_robot(arm, robot_state)
        if error is not None:
            return None, error
        assert robot is not None
        error = self._pose_error(robot_state, pose)
        if error is not None:
            return None, error
        planner, _, interpolation_dt = self._ensure_planner()
        try:
            result = planner.plan_path(
                np.asarray(robot_state.joint_positions[arm], dtype=np.float64),
                self._pose_vector(pose),
                real_robot_pose=list(robot.entity_origin_pose),
            )
        except Exception as exc:
            return None, ApiError(
                ErrorCode.PLANNING_FAILED,
                f"cuRobo planning failed: {type(exc).__name__}: {exc}",
                details={"provider": PLANNER_NAME},
            )
        if result.get("status") != "Success":
            return None, ApiError(
                ErrorCode.PLANNING_FAILED, "no trajectory found", details={"provider": PLANNER_NAME}
            )
        positions = np.asarray(result["position"], dtype=np.float64)
        if positions.ndim != 2 or positions.shape[0] == 0:
            return None, ApiError(
                ErrorCode.PLANNING_FAILED,
                "cuRobo returned an empty trajectory",
                details={"provider": PLANNER_NAME},
            )
        return (
            resample_waypoints(
                positions,
                source_dt=interpolation_dt,
                target_dt=self.control_period_s,
            ),
            None,
        )

    def _trajectory(
        self,
        robot_state: RobotState,
        waypoints: np.ndarray,
        arm: str,
        gripper_position: float | None,
        mode: str,
    ) -> Trajectory:
        gripper = float(robot_state.gripper_positions[arm])
        if gripper_position is not None:
            gripper = float(np.clip(gripper_position, 0.0, 1.0))
        return Trajectory(
            joint_positions=np.asarray(waypoints, dtype=np.float64),
            dt_s=self.control_period_s,
            joint_names=robot_state.joint_names[arm],
            planner=f"{PLANNER_NAME}_{mode}",
            collision_aware=True,
            expected_start=robot_state,
            arm=arm,
            gripper_positions=np.full(len(waypoints), gripper),
            embodiment=robot_state.embodiment,
        )

    def plan_to_pose(
        self,
        robot_state: RobotState,
        target_pose: Pose,
        *,
        arm: str = "primary",
        gripper_position: float | None = None,
        scene: Any | None = None,
        context: Any | None = None,
        time_dilation_factor: float | None = None,
        interpolation_dt_s: float | None = None,
        maximum_trajectory_dt_s: float | None = None,
    ) -> PlanResult:
        del scene, context, time_dilation_factor, interpolation_dt_s, maximum_trajectory_dt_s
        waypoints, error = self._pose_waypoints(robot_state, target_pose, arm)
        if waypoints is None:
            return PlanResult(ok=False, error=error)
        return PlanResult(
            ok=True,
            trajectory=self._trajectory(robot_state, waypoints, arm, gripper_position, "pose"),
            diagnostics={
                "provider": PLANNER_NAME,
                "planning_mode": "pose",
                "waypoints": int(len(waypoints)),
            },
        )

    # -------------------------------------------------------- joint planning
    def plan_to_joints(
        self,
        robot_state: RobotState,
        target_joints: np.ndarray,
        *,
        arm: str = "primary",
        gripper_position: float | None = None,
        scene: Any | None = None,
        context: Any | None = None,
        time_dilation_factor: float | None = None,
        interpolation_dt_s: float | None = None,
        maximum_trajectory_dt_s: float | None = None,
    ) -> PlanResult:
        del scene, context, time_dilation_factor, interpolation_dt_s, maximum_trajectory_dt_s
        robot, error = self._arm_robot(arm, robot_state)
        if error is not None:
            return PlanResult(ok=False, error=error)
        assert robot is not None
        target = np.asarray(target_joints, dtype=np.float64)
        if target.shape != (6,) or not bool(np.all(np.isfinite(target))):
            return PlanResult(
                ok=False,
                error=ApiError(
                    ErrorCode.INVALID_REQUEST, "joint target must contain 6 finite values"
                ),
            )
        planner, _, interpolation_dt = self._ensure_planner()
        try:
            result = planner.plan_joint(
                np.asarray(robot_state.joint_positions[arm], dtype=np.float64), target
            )
        except Exception as exc:
            return PlanResult(
                ok=False,
                error=ApiError(
                    ErrorCode.PLANNING_FAILED,
                    f"cuRobo joint planning failed: {type(exc).__name__}: {exc}",
                    details={"provider": PLANNER_NAME},
                ),
            )
        if result.get("status") != "Success":
            return PlanResult(
                ok=False,
                error=ApiError(
                    ErrorCode.PLANNING_FAILED,
                    "no joint-space trajectory found",
                    details={"provider": PLANNER_NAME},
                ),
            )
        waypoints = resample_waypoints(
            np.asarray(result["position"], dtype=np.float64),
            source_dt=interpolation_dt,
            target_dt=self.control_period_s,
        )
        return PlanResult(
            ok=True,
            trajectory=self._trajectory(robot_state, waypoints, arm, gripper_position, "cspace"),
            diagnostics={
                "provider": PLANNER_NAME,
                "planning_mode": "cspace",
                "waypoints": int(len(waypoints)),
            },
        )

    # ------------------------------------------------------- synchronized
    def plan_synchronized_motion(
        self,
        robot_state: RobotState,
        targets: Mapping[str, Pose],
        *,
        gripper_positions: Mapping[str, float] | None = None,
        scene: Any | None = None,
        context: Any | None = None,
        time_dilation_factor: float | None = None,
        interpolation_dt_s: float | None = None,
        maximum_trajectory_dt_s: float | None = None,
    ) -> SynchronizedPlanResult:
        del scene, context, time_dilation_factor, interpolation_dt_s, maximum_trajectory_dt_s
        resolved = {str(arm): pose for arm, pose in targets.items()}
        if set(resolved) != set(robot_state.arms):
            return SynchronizedPlanResult(
                ok=False,
                error=ApiError(ErrorCode.INVALID_REQUEST, "targets must name every robot arm"),
            )
        for arm, pose in resolved.items():
            if not isinstance(pose, Pose):
                return SynchronizedPlanResult(
                    ok=False,
                    error=ApiError(
                        ErrorCode.UNSUPPORTED, "synchronized planning requires pose targets"
                    ),
                )
        paths: dict[str, np.ndarray] = {}
        for arm, pose in resolved.items():
            waypoints, error = self._pose_waypoints(robot_state, pose, arm)
            if waypoints is None:
                return SynchronizedPlanResult(ok=False, error=error)
            paths[arm] = waypoints
        count = max(len(waypoints) for waypoints in paths.values())
        aligned = {
            arm: _pad_last(waypoints, count) for arm, waypoints in paths.items()
        }
        grippers = dict(gripper_positions or robot_state.gripper_positions)
        trajectory = SynchronizedTrajectory(
            joint_positions=aligned,
            dt_s=self.control_period_s,
            joint_names={arm: robot_state.joint_names[arm] for arm in aligned},
            planner=PLANNER_NAME,
            collision_aware=True,
            expected_start=robot_state,
            gripper_positions={
                arm: np.full(count, float(np.clip(grippers[arm], 0.0, 1.0))) for arm in aligned
            },
            embodiment=robot_state.embodiment,
        )
        return SynchronizedPlanResult(
            ok=True,
            trajectory=trajectory,
            diagnostics={"provider": PLANNER_NAME, "waypoints": count},
        )


def _embodiment(robot_state: Any) -> str:
    return getattr(robot_state, "embodiment", "robodojo")


def _pad_last(waypoints: np.ndarray, count: int) -> np.ndarray:
    if len(waypoints) >= count:
        return waypoints
    padding = np.repeat(waypoints[-1][None, :], count - len(waypoints), axis=0)
    return np.concatenate([waypoints, padding], axis=0)


__all__ = ["PLANNER_NAME", "RoboDojoPlanner", "resample_waypoints"]
