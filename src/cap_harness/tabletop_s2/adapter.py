"""Typed, frame-explicit adapter for the S2 tabletop workstation (scene_v6c / iw006).

The native environment is the policy-free MuJoCo station shipped in
``third_party/Fenglong_EdenSim/tabletop_s2`` (Plant: 2 ms physics scheduler, 24 position
servos, SH3075 pneumatic jaw with a per-replicate 0.2-1.0 s ramp, ``rm2`` sensor rig).
The public observation is the two onboard RGB-D cameras plus left-arm proprioception and
the wrist F/T reading; the public frame is ``base_link`` (the robot never moves in this
model -- ``chassis_drive`` translates the station instead).

Success is the benchmark's own two-stage predicate (``runtime/evaluators.py``):
Stage 1 rotary-turntable seating is latched world-side from the audit samples while the
disk is released near the rotary seat; Stage 2 spindle insertion is scored on the final
at-rest state. Both go through ``ideal_world.seat_check`` -> ``friction_world``
``physical_check_iw005`` so the at-rest, metal-penetration and reference-envelope checks
apply, without ever trusting a policy-reported stage label.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
import importlib
import math
import os
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from cap_harness.contracts import (
    ArmCommand,
    CameraObservation,
    ExecutionResult,
    ExecutionStatus,
    Observation,
    Pose,
    RobotAction,
    RobotState,
    StepResult,
    SynchronizedTrajectory,
    TaskContext,
    Trajectory,
    TrajectorySettleMonitor,
)
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.geometry import matrix_to_pose
from cap_harness.tabletop_s2.codec import (
    JAW_STROKE_M,
    LEFT_JOINT_NAMES,
    TabletopS2Codec,
)
from cap_harness.tabletop_s2.kinematics import (
    LIFTER_JOINT_NAMES,
    LIFTER_COMMAND_LIMIT_RAD,
    TabletopS2Kinematics,
    quaternion_wxyz_from_matrix,
    wrap_angle,
)
from cap_harness.tabletop_s2.registry import (
    CAMERA_NAMES,
    TabletopS2TaskMetadata,
    TabletopS2TaskRegistry,
    scene_path,
    tabletop_root,
)

CONTROL_FREQUENCY = 25.0
CONTROL_PERIOD_S = 1.0 / CONTROL_FREQUENCY
SCHEDULER_DT_S = 0.002
TICKS_PER_CONTROL = int(round(CONTROL_PERIOD_S / SCHEDULER_DT_S))
SETTLE_TOLERANCE_RAD = 0.01
STALE_START_TOLERANCE_RAD = 0.02
JAW_RAMP_TIMEOUT_S = 2.5
JAW_STALL_WINDOW_S = 0.3
JAW_STALL_M = 1e-4
ROTARY_LATCH_RADIUS_M = 0.12
HEAD_CAMERA = "s2_head_rgbd"


def _supported_head_depth(depth: np.ndarray) -> np.ndarray:
    """Suppress isolated stereo returns using neighboring depth samples only."""
    valid = np.isfinite(depth) & (depth > 0)
    measured = np.where(valid, depth, 0)
    padded = np.pad(measured, 1)
    height, width = measured.shape
    supported = np.zeros(measured.shape, dtype=bool)
    # Stereo depth is quantized in mm and its noise grows with range squared.
    # Require just one consistent neighbor so a one-pixel-wide edge survives.
    tolerance = 0.003 + 0.015 * np.square(measured)
    for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        neighbor = padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
        supported |= (neighbor > 0) & (np.abs(neighbor - measured) <= tolerance)
    return np.where(valid & supported, measured, 0)



# Fixed-robot benchmark spec (FIXED_ROBOT_BENCHMARK_AND_REGIONS.md, scene_v7).
RIGHT_ARM_JOINTS = (
    "R_shoulder_pitch_joint",
    "R_shoulder_roll_joint",
    "R_shoulder_yaw_joint",
    "R_elbow_roll_joint",
    "R_elbow_yaw_joint",
    "R_wrist_pitch_joint",
    "R_wrist_roll_joint",
)
RIGHT_PARK_RAD = (1.212, -0.613, 1.941, 0.013, 0.217, 0.816, -0.329)
TORSO_PITCH_MAX_RAD = math.radians(30.0)
RIGHT_PARK_TOL_RAD = 0.02
PICK_LIFT_MIN_M = 0.100
REGRASP_LIFT_MIN_M = 0.075
STABLE_SEAT_SAMPLES = 3
PINNED_SHA = "1be936f11fb360b43f782a42ac27fdb87c2aa2e9"


def verify_runtime(root: Path) -> None:
    overrides = sorted(key for key in os.environ if key.startswith("COAP_"))
    if overrides:
        raise RuntimeError(f"Tabletop S2 forbids runtime overrides: {', '.join(overrides)}")

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(root), *args], text=True
        ).strip()

    if git("rev-parse", "HEAD") != PINNED_SHA or git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError(f"Tabletop S2 requires a clean upstream checkout at {PINNED_SHA}")


def _load_runtime(root: Path):
    """Import the simulator checkout's runtime without polluting the harness namespace."""
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    plant_module = importlib.import_module("tabletop_s2.runtime.plant")
    observations = importlib.import_module("tabletop_s2.runtime.observations")
    ideal_world = importlib.import_module("tabletop_s2.runtime.ideal_world")
    friction_world = importlib.import_module("tabletop_s2.runtime.friction_world")
    return plant_module, observations, ideal_world, friction_world


def _pose2(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = [x, y]
    return T


class TabletopS2Adapter:
    """ASPIRE environment adapter over one S2 tabletop station + case layout."""

    embodiment = "tabletop_s2"
    BASE_FRAME = "base_link"
    gripper_holds_intermediate = False
    arms = ("primary",)

    def __init__(
        self,
        *,
        registry: TabletopS2TaskRegistry | None = None,
        run_observer: object | None = None,
        camera_width: int = 960,
        camera_height: int = 576,
        horizon: int = 1500,
        sensors: str | None = None,
        replicate: int | None = None,
        root: str | Path | None = None,
        plant_factory: Callable[[Mapping[str, Any], int, str], object] | None = None,
        settle_tolerance_rad: float = SETTLE_TOLERANCE_RAD,
    ) -> None:
        self.registry = registry if registry is not None else TabletopS2TaskRegistry(root)
        self.run_observer = run_observer
        self.camera_width = int(camera_width)
        self.camera_height = int(camera_height)
        self.horizon = int(horizon)
        self._root = Path(root) if root is not None else tabletop_root()
        self._sensors = sensors or "realistic"
        self._fixed_replicate = None if replicate is None else int(replicate)
        self._plant_factory = plant_factory
        self.control_frequency = CONTROL_FREQUENCY
        self.control_period_s = CONTROL_PERIOD_S
        self.settle_tolerance_rad = float(settle_tolerance_rad)
        self._runtime: tuple[Any, Any, Any, Any] | None = None
        self._plant: Any | None = None
        self._metadata: TabletopS2TaskMetadata | None = None
        self._codec: TabletopS2Codec | None = None
        self._kinematics: TabletopS2Kinematics | None = None
        self._seats: Mapping[str, Any] | None = None
        self._desk_bounds: tuple[np.ndarray, np.ndarray] | None = None
        self._fixed_base = False
        self._initial_disk_z: float | None = None
        self._rotary_latch_index: int | None = None
        self._rotary_ok = False
        self._rotary_evidence: dict[str, Any] | None = None
        self._sample_cursor = 0
        # Episode-wide posture peaks (scoring inputs) and the public odometry pose.
        self._peak_lifter_sum_rad = 0.0
        self._peak_right_park_error_rad = 0.0
        self._base_odom = np.zeros(3)
        self.success_diagnostics: dict[str, Any] = {}
        self.success_observed_step: int | None = None

    # ------------------------------------------------------------------ reset
    def reset(self, task_ref: object, seed: int) -> Observation:
        if isinstance(task_ref, TabletopS2TaskMetadata):
            metadata = task_ref
        elif isinstance(task_ref, (tuple, list)) and len(task_ref) == 2:
            metadata = self.registry.resolve(str(task_ref[0]), int(task_ref[1]))
        else:
            raise ValueError("tabletop_s2 reset expects TabletopS2TaskMetadata or (suite, task_id)")
        if self._plant is not None:
            self._plant.close()
            self._plant = None
        replicate = (
            int(self._fixed_replicate)
            if self._fixed_replicate is not None
            else int(seed) % 3
        )
        if self._plant_factory is None:
            verify_runtime(self._root)
        runtime = self._load_runtime()
        if self._plant_factory is not None:
            plant = self._plant_factory(metadata.case, replicate, self._sensors)
        else:
            plant = runtime[0].Plant(
                scene_path(self._root), dict(metadata.case), replicate=replicate, sensors=self._sensors
            )
        self._plant = plant
        self._metadata = metadata
        self._codec = TabletopS2Codec(plant)
        self._kinematics = TabletopS2Kinematics(plant.model)
        # Cache the seats in the scene frame before any chassis motion (seat_geometry reads
        # the model; scene_frame() compensates for a driven base at scoring time).
        self._seats = runtime[2].seats_of(plant)
        self._desk_bounds = self._compute_desk_bounds(plant)
        self._rotary_ok = False
        self._rotary_evidence = None
        self._rotary_latch_index = None
        self._fixed_base = bool(metadata.fixed_base)
        self._initial_disk_z = float(plant.data.body("workpiece").xpos[2])
        self._peak_lifter_sum_rad = 0.0
        self._peak_right_park_error_rad = 0.0
        self._base_odom = np.zeros(3)
        self._audit_active = False
        self._strict_contact_peak = 0.0
        self._base_motion_mm = 0.0
        self._base_yaw_delta_rad = 0.0
        self._rotary_streak = 0
        self._rotary_ref_ok = False
        self._rotary_samples = deque(maxlen=48)
        if self._fixed_base:
            self._park_right_arm()
            self._initial_disk_z = float(plant.data.body("workpiece").xpos[2])
        self._sample_cursor = len(plant.audit.poses)
        self._audit_active = True
        self._base_initial = np.asarray(plant.base_true, dtype=float).copy()
        self._lifter_indices = [int(plant.model.joint(n).qposadr[0]) for n in LIFTER_JOINT_NAMES]
        self._right_indices = [int(plant.model.joint(n).qposadr[0]) for n in RIGHT_ARM_JOINTS]
        self._floor_geom = int(plant.model.geom("floor").id)
        if self._fixed_base:
            self._audit_fixed_tick()
        self.success_diagnostics = {}
        self.success_observed_step = None
        return self.get_observation()

    def _park_right_arm(self) -> None:
        """Fixed-robot spec: park the right arm at RIGHT_PARK (avoids interference)."""
        plant = self._require_plant()
        for name, value in zip(RIGHT_ARM_JOINTS, RIGHT_PARK_RAD):
            plant.set_controls(int(plant.model.actuator(f"s2_{name}").id), float(value))
        # Let the position servos reach the park posture (0.5 s of simulated time).
        self._advance(int(round(0.5 / SCHEDULER_DT_S)))
        # Parking can displace the fixed waist. The 10-DoF IK holds that joint
        # at its seed value, so the episode must start with the waist settled.
        waist = plant.model.joint("waist_yaw_joint")
        position = int(waist.qposadr[0])
        velocity = int(waist.dofadr[0])
        for _ in range(75):
            if (
                abs(float(plant.data.qpos[position]) - plant.waist_reference) <= 3e-4
                and abs(float(plant.data.qvel[velocity])) <= 1e-3
            ):
                return
            self._advance(TICKS_PER_CONTROL)
        raise RuntimeError("fixed-base waist did not settle after parking the right arm")

    # ------------------------------------------------------------------ runtime
    @staticmethod
    def _compute_desk_bounds(plant: Any) -> tuple[np.ndarray, np.ndarray]:
        """Scene-frame AABB (x, y) of the desk panels the base must stay outside."""
        import mujoco

        model = plant.model
        data = plant.data
        mujoco.mj_forward(model, data)
        lo = np.array([np.inf, np.inf])
        hi = np.array([-np.inf, -np.inf])
        for name in ("working_panel", "right_panel"):
            geom_id = model.geom(name).id
            if geom_id < 0:
                continue
            aabb = np.asarray(model.geom_aabb[geom_id], dtype=np.float64).reshape(2, 3)
            rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
            position = np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
            corners = np.array(
                [
                    [aabb[i, 0], aabb[j, 1], aabb[k, 2]]
                    for i in (0, 1) for j in (0, 1) for k in (0, 1)
                ]
            )
            world = corners @ rotation.T + position
            lo = np.minimum(lo, world[:, :2].min(axis=0))
            hi = np.maximum(hi, world[:, :2].max(axis=0))
        return lo, hi

    def _desk_contains(self, x: float, y: float, *, margin: float = 0.02) -> bool:
        if self._desk_bounds is None:
            return False
        lo, hi = self._desk_bounds
        return bool(
            lo[0] - margin <= float(x) <= hi[0] + margin
            and lo[1] - margin <= float(y) <= hi[1] + margin
        )

    def desk_bounds(self) -> tuple[float, float, float, float]:
        lo, hi = self._desk_bounds
        return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])

    def _load_runtime(self) -> tuple[Any, Any, Any, Any]:
        if self._runtime is None:
            self._runtime = _load_runtime(self._root)
        return self._runtime

    def _require_plant(self) -> Any:
        if self._plant is None:
            raise RuntimeError("tabletop_s2 adapter is not reset")
        return self._plant

    # ------------------------------------------------------------------ task context
    def get_task_context(self) -> TaskContext:
        metadata = self._metadata
        if metadata is None:
            raise RuntimeError("tabletop_s2 adapter is not reset")
        return TaskContext(
            suite=metadata.suite_name,
            task_id=metadata.task_id,
            task_name=metadata.task_name,
            language=metadata.language,
            family=metadata.family,
            metadata={
                "camera_names": list(metadata.camera_names),
                "case_id": int(metadata.case.get("id", metadata.task_id)),
                "environment": metadata.environment,
                "horizon": metadata.horizon,
                "robots": list(metadata.robots),
            },
        )

    def get_task_metadata(self) -> Mapping[str, object]:
        metadata = self._metadata
        if metadata is None:
            raise RuntimeError("tabletop_s2 adapter is not reset")
        return MappingProxyType(metadata.to_manifest_record())

    def get_controller_metadata(self) -> Mapping[str, object]:
        self._require_plant()
        return MappingProxyType(
            {
                "embodiment": self.embodiment,
                "control_frequency": self.control_frequency,
                "control_period_s": self.control_period_s,
                "joint_names": list(LEFT_JOINT_NAMES),
                "lifter_joint_names": list(LIFTER_JOINT_NAMES),
                "gripper_stroke_m": JAW_STROKE_M,
                "gripper_convention": "0=closed, 1=open",
                "base_frame": self.BASE_FRAME,
                "sensors": self._sensors,
                "horizon": self.horizon,
            }
        )

    # ------------------------------------------------------------------ observations
    def _camera_observation(self, name: str) -> CameraObservation:
        plant = self._require_plant()
        observations = self._runtime[1]
        frame = observations.get_camera_rgbd(plant, name, include_cloud=False)
        return CameraObservation(
            rgb=frame["rgb"],
            depth_m=_supported_head_depth(frame["depth"]),
            intrinsics=frame["K"],
            frame=f"camera/{name}",
            camera_pose=matrix_to_pose(frame["T_base_cam"], frame=self.BASE_FRAME),
            timestamp_s=float(frame["t"]),
        )

    def encoder_qpos(self, proprioception=None) -> np.ndarray:
        """Calibrated robot configuration with only encoder channels overwritten."""
        plant = self._require_plant()
        prop = (
            self._runtime[1].get_proprioception(plant)
            if proprioception is None else proprioception
        )
        qpos = plant.model.key("installed").qpos.copy()
        for name, value in zip(prop["joint_names"], prop["qpos"]):
            qpos[plant.model.joint(name).qposadr[0]] = float(value)
        # The arm encoder list omits the jaw. Each opposed slide follows
        # half the public piston stroke (station.xml piston_to_* couplings).
        stroke = float(np.clip(prop["jaw_position_m"], 0.0, JAW_STROKE_M))
        qpos[plant.model.joint("piston_travel").qposadr[0]] = stroke
        for side in ("negative", "positive"):
            qpos[plant.model.joint(f"pneumatic_slide_{side}").qposadr[0]] = 0.5 * stroke
        return qpos

    def _robot_state(self) -> RobotState:
        plant = self._require_plant()
        prop = self._runtime[1].get_proprioception(plant)
        names = list(prop["joint_names"])
        index = {n: i for i, n in enumerate(names)}
        q = np.array([prop["qpos"][index[n]] for n in LEFT_JOINT_NAMES], dtype=np.float64)
        qd = np.array([prop["qvel"][index[n]] for n in LEFT_JOINT_NAMES], dtype=np.float64)
        # Public TCP pose = joint-encoder forward kinematics through the calibrated
        # model. The simulator site read stays scorer-internal (god channel).
        qpos = self.encoder_qpos(prop)
        eef = matrix_to_pose(self._kinematics.tcp_pose(qpos), frame=self.BASE_FRAME)
        jaw = float(prop["jaw_position_m"])
        return RobotState(
            joint_positions={"primary": q},
            joint_velocities={"primary": qd},
            end_effector_poses={"primary": eef},
            gripper_positions={"primary": float(np.clip(1.0 - jaw / JAW_STROKE_M, 0.0, 1.0))},
            base_frame=self.BASE_FRAME,
            joint_names={"primary": LEFT_JOINT_NAMES},
            timestamp_s=float(prop["t"]),
            embodiment=self.embodiment,
        )

    def jaw_opening(self) -> float:
        """Read the public piston encoder without recomputing full arm FK."""
        prop = self._runtime[1].get_proprioception(self._require_plant())
        return float(np.clip(1.0 - prop["jaw_position_m"] / JAW_STROKE_M, 0.0, 1.0))

    def get_robot_state(self) -> RobotState:
        return self._robot_state()

    def get_observation(self) -> Observation:
        plant = self._require_plant()
        cameras = {name: self._camera_observation(name) for name in CAMERA_NAMES}
        return Observation(
            cameras=cameras,
            robot_state=self._robot_state(),
            task_context=self.get_task_context(),
            timestamp_s=float(plant.time),
        )

    # ------------------------------------------------------------------ advance + success latch
    def _advance(self, ticks: int) -> None:
        plant = self._require_plant()
        if self._fixed_base and self._audit_active:
            for _ in range(int(ticks)):
                plant.advance(1)
                self._audit_fixed_tick()
                self._after_advance()
        else:
            plant.advance(int(ticks))
            if self._audit_active:
                self._after_advance()

    def _audit_fixed_tick(self) -> None:
        import mujoco

        plant = self._require_plant()
        data, audit = plant.data, plant.audit
        self._peak_lifter_sum_rad = max(
            self._peak_lifter_sum_rad, abs(float(np.sum(data.qpos[self._lifter_indices])))
        )
        right_error = np.max(np.abs(data.qpos[self._right_indices] - RIGHT_PARK_RAD))
        self._peak_right_park_error_rad = max(self._peak_right_park_error_rad, float(right_error))
        base_delta = np.asarray(plant.base_true, dtype=float) - self._base_initial
        self._base_motion_mm = max(self._base_motion_mm, 1000.0 * float(np.linalg.norm(base_delta[:2])))
        self._base_yaw_delta_rad = max(self._base_yaw_delta_rad, abs(float(base_delta[2])))
        a, b = data.contact.geom[:data.ncon].T
        # Keep the upstream classification of unexpected contact, without its
        # 0.1 N recording floor or coarser sampling interval.
        hit = ((audit.tool[a] & audit.fixed[b]) | (audit.fixed[a] & audit.tool[b])
               | (audit.arm_side[a] * audit.arm_side[b] < 0)
               | ((a == self._floor_geom) & (audit.arm_side[b] != 0))
               | ((b == self._floor_geom) & (audit.arm_side[a] != 0)))
        load = np.empty(6)
        for index in np.flatnonzero(hit):
            mujoco.mj_contactForce(plant.model, data, int(index), load)
            self._strict_contact_peak = max(self._strict_contact_peak, float(load[0]))

    def _after_advance(self) -> None:
        plant = self._require_plant()
        if self._rotary_ok:
            self._sample_cursor = len(plant.audit.poses)
            return
        audit = plant.audit
        count = len(audit.poses)
        if count <= self._sample_cursor:
            return
        ideal_world = self._runtime[2]
        friction_world = self._runtime[3]
        seats = self._seats or ideal_world.seats_of(plant)
        rotary_pose = np.asarray(seats["rotary"].pose, dtype=np.float64)
        for i in range(max(self._sample_cursor, 1), count):
            P = np.asarray(audit.poses[i], dtype=np.float64)
            held = bool(audit.held[i]) if i < len(audit.held) else False
            if held:
                self._rotary_streak = 0
                continue
            scene_pose = friction_world.scene_frame(plant, P) if hasattr(friction_world, "scene_frame") else P
            if float(np.linalg.norm(scene_pose[:3, 3] - rotary_pose[:3, 3])) > ROTARY_LATCH_RADIUS_M:
                self._rotary_streak = 0
                continue
            previous = np.asarray(audit.poses[i - 1], dtype=np.float64) if i >= 1 else None
            qpos = audit.qpos[i] if i < len(getattr(audit, "qpos", ())) else None
            try:
                ok, evidence = ideal_world.seat_check(
                    plant, "rotary", P, previous=previous, held=held,
                    t=float(audit.time[i]), qpos=qpos,
                )
            except Exception as exc:  # noqa: BLE001 - scoring never breaks stepping
                self.success_diagnostics.setdefault("rotary_errors", []).append(repr(exc))
                self._rotary_streak = 0
                continue
            self._rotary_ref_ok |= bool(ok)
            if self._fixed_base:
                support = audit.forces[i]
                valid = (ok and bool(evidence.get("in_window")) and bool(evidence.get("at_rest"))
                         and not np.any(support[1:3] > 0.0) and support[3] > 0.0)
                self._rotary_streak = self._rotary_streak + 1 if valid else 0
                # Post-episode diagnosis only. Do not expose audit fields to policy tools.
                self._rotary_samples.append({
                    "sample": i, "time_s": round(float(audit.time[i]), 4),
                    "reference_ok": bool(ok), "streak": self._rotary_streak,
                    "jaw_N": [round(float(v), 4) for v in support[1:3]],
                    "rotary_N": round(float(support[3]), 4),
                    **{k: evidence.get(k) for k in (
                        "depth_mm", "lateral_mm", "tilt_deg", "clock_error_deg",
                        "at_rest", "in_window", "failed",
                    )},
                })
                ok = self._rotary_streak >= STABLE_SEAT_SAMPLES
            if ok:
                self._rotary_ok = True
                self._rotary_latch_index = i
                self._rotary_evidence = dict(evidence, sample=i)
                break
        self._sample_cursor = count

    def _score_seat(self, name: str, index: int = -1) -> tuple[bool, dict[str, Any] | None]:
        plant = self._require_plant()
        audit = plant.audit
        if len(audit.poses) < 2:
            return False, None
        P = np.asarray(audit.poses[index], dtype=np.float64)
        previous = np.asarray(audit.poses[index - 1], dtype=np.float64)
        held = bool(audit.held[index]) if len(audit.held) else False
        qpos = audit.qpos[index] if len(getattr(audit, "qpos", ())) else None
        try:
            return self._runtime[2].seat_check(
                plant, name, P, previous=previous, held=held,
                t=float(audit.time[index]), qpos=qpos,
            )
        except Exception as exc:  # noqa: BLE001
            self.success_diagnostics.setdefault(f"{name}_errors", []).append(repr(exc))
            return False, {"error": repr(exc)}

    def _settle(self, seconds: float) -> None:
        ticks = max(1, int(round(seconds / SCHEDULER_DT_S)))
        self._advance(ticks)

    def check_success(self) -> bool:
        if self._plant is None:
            return False
        # Let a just-released casting come to rest so the at-rest predicate is measurable.
        self._settle(0.4)
        if not self._rotary_ok:
            self._after_advance()
        spindle_ref_ok, spindle_evidence = self._score_seat("spindle")
        spindle_ok = spindle_ref_ok
        if self._fixed_base:
            audit = self._plant.audit
            spindle_ok = spindle_ok and len(audit.poses) > STABLE_SEAT_SAMPLES
            for index in range(-STABLE_SEAT_SAMPLES, 0):
                if not spindle_ok or audit.held[index]:
                    spindle_ok = False
                    break
                support = audit.forces[index]
                if np.any(support[1:3] > 0.0) or support[4] <= 0.0:
                    spindle_ok = False
                    break
                ok, evidence = self._score_seat("spindle", index)
                spindle_ok = ok and bool(evidence and evidence.get("at_rest"))
        rotary_ok = bool(self._rotary_ok)
        pick_lift, regrasp_lift = self._lift_metrics()
        contact = self._station_contact_peak()
        base_move = self._base_move_mm()
        fixed = bool(self._fixed_base)
        contact_ok = contact == 0.0 if fixed else contact <= 1.0
        base_ok = (base_move == 0.0 and self._base_yaw_delta_rad == 0.0) if fixed else True
        pick_ok = pick_lift >= PICK_LIFT_MIN_M
        regrasp_ok = regrasp_lift >= REGRASP_LIFT_MIN_M
        # Measured posture limits (fixed-robot spec, section 2.2): torso pitch hard
        # ceiling and the parked right arm, both checked on the episode-wide peak.
        torso_peak_deg = math.degrees(self._peak_lifter_sum_rad)
        right_peak = float(self._peak_right_park_error_rad)
        torso_ok = self._peak_lifter_sum_rad <= TORSO_PITCH_MAX_RAD
        right_ok = right_peak <= RIGHT_PARK_TOL_RAD
        strict = bool(
            rotary_ok and spindle_ok and pick_ok and regrasp_ok and contact_ok
            and base_ok and torso_ok and right_ok
        )
        self.success_diagnostics = {
            "strict_score": strict if fixed else bool(rotary_ok and spindle_ok),
            "reference_seats": {"rotary": self._rotary_ref_ok, "spindle": spindle_ref_ok},
            "torso_ok": torso_ok,
            "right_park_ok": right_ok,
            "contact_ok": contact_ok,
            "base_ok": base_ok,
            "rotary": rotary_ok,
            "spindle": bool(spindle_ok),
            "pick_lift_m": round(pick_lift, 4),
            "regrasp_lift_m": round(regrasp_lift, 4),
            "pick_lift_ok": pick_ok,
            "regrasp_lift_ok": regrasp_ok,
            "max_unintended_station_contact_N": contact,
            "base_move_mm": round(base_move, 4),
            "max_lifter_pitch_deg": round(torso_peak_deg, 3),
            "right_park_max_error_rad": round(right_peak, 5),
            "fixed_base": fixed,
            "rotary_evidence": self._rotary_evidence,
            "rotary_samples": list(self._rotary_samples),
            # Diagnosis only, after the episode. The strict rotary latch
            # above still requires consecutive released, supported samples.
            "rotary_final_evidence": self._score_seat("rotary")[1] if fixed and not rotary_ok else None,
            "spindle_evidence": spindle_evidence,
            "replicate": getattr(self._plant, "replicate", None),
        }
        if fixed:
            # Fixed-robot benchmark: all seven predicates must hold (zero contact, zero
            # base move, torso pitch within 30 deg, right arm parked).
            return strict
        return bool(rotary_ok and spindle_ok)

    def _lift_metrics(self) -> tuple[float, float]:
        """(pick lift, regrasp lift) of the held casting, from the audit samples."""
        if self._plant is None or self._initial_disk_z is None:
            return 0.0, 0.0
        plant = self._plant
        audit = plant.audit
        seats = self._seats or {}
        rotary = seats.get("rotary")
        rotary_z = float(np.asarray(rotary.pose, float)[2, 3]) if rotary is not None else 0.0
        pick = 0.0
        regrasp = 0.0
        pick_samples: deque[float] = deque(maxlen=STABLE_SEAT_SAMPLES)
        regrasp_samples: deque[float] = deque(maxlen=STABLE_SEAT_SAMPLES)
        for index, pose in enumerate(audit.poses):
            held = bool(audit.held[index]) if index < len(audit.held) else False
            regrasp_phase = self._rotary_latch_index is not None and index >= self._rotary_latch_index
            samples = regrasp_samples if regrasp_phase else pick_samples
            if not held:
                samples.clear()
                continue
            z_scene = float(np.asarray(pose, float)[2, 3])
            initial_z = rotary_z if regrasp_phase else float(self._initial_disk_z)
            samples.append(z_scene - initial_z)
            if self._fixed_base and len(samples) < samples.maxlen:
                continue
            height = min(samples) if self._fixed_base else samples[-1]
            if regrasp_phase:
                regrasp = max(regrasp, height)
            else:
                pick = max(pick, height)

        return pick, regrasp

    @staticmethod
    def _pose2(x: float, y: float, yaw: float) -> np.ndarray:
        c, s = math.cos(yaw), math.sin(yaw)
        T = np.eye(4)
        T[:2, :2] = [[c, -s], [s, c]]
        T[:2, 3] = [x, y]
        return T

    def _station_contact_peak(self) -> float:
        if self._plant is None:
            return 0.0
        if self._fixed_base:
            return self._strict_contact_peak
        strikes = getattr(getattr(self._plant, "audit", None), "station_strikes", {}) or {}
        return float(max((float(v[0]) for v in strikes.values()), default=0.0))

    def _base_move_mm(self) -> float:
        if self._plant is None:
            return 0.0
        if self._fixed_base:
            return self._base_motion_mm
        moves = getattr(self._plant, "chassis_moves", []) or []
        total = 0.0
        for record in moves:
            commanded = record.get("commanded") or [0.0, 0.0, 0.0]
            total += abs(float(commanded[0])) + abs(float(commanded[1]))
        return total * 1000.0

    # ------------------------------------------------------------------ actions
    def _primary_command(self, action: RobotAction) -> ArmCommand:
        if not isinstance(action, RobotAction):
            raise ValueError("action must be a RobotAction")
        if action.embodiment != self.embodiment:
            raise ValueError(
                f"action embodiment {action.embodiment!r} does not match {self.embodiment!r}"
            )
        command = action.arms.get("primary")
        if command is None or len(action.arms) != 1:
            raise ValueError("tabletop_s2 accepts exactly one arm command named 'primary'")
        return command

    def step(self, action: RobotAction) -> StepResult:
        try:
            command = self._primary_command(action)
        except ValueError as exc:
            return StepResult(
                ok=False,
                error=ApiError(ErrorCode.INVALID_REQUEST, str(exc)),
            )
        assert self._codec is not None
        self._codec.apply(command.target, command.gripper_position)
        self._advance(TICKS_PER_CONTROL)
        return StepResult(ok=True, observation=self.get_observation())

    def execute_trajectory(self, trajectory: Trajectory | SynchronizedTrajectory) -> ExecutionResult:
        if not isinstance(trajectory, Trajectory | SynchronizedTrajectory):
            raise ValueError("trajectory must be a Trajectory or SynchronizedTrajectory")
        if trajectory.embodiment != self.embodiment:
            raise ValueError(
                f"trajectory embodiment {trajectory.embodiment!r} does not match {self.embodiment!r}"
            )
        if not np.isclose(trajectory.dt_s, self.control_period_s, atol=1e-9, rtol=0.0):
            raise ValueError("trajectory dt_s must equal the tabletop_s2 control period (25 Hz)")
        state = self.get_robot_state()
        if isinstance(trajectory, Trajectory):
            if trajectory.arm != "primary":
                raise ValueError("tabletop_s2 has a single primary arm")
            positions = {trajectory.arm: trajectory.joint_positions}
            names = {trajectory.arm: trajectory.joint_names}
            grippers = (
                None
                if trajectory.gripper_positions is None
                else {trajectory.arm: np.asarray(trajectory.gripper_positions, dtype=np.float64)}
            )
            count = len(trajectory.joint_positions)
        else:
            positions = {arm: np.asarray(values) for arm, values in trajectory.joint_positions.items()}
            names = {arm: tuple(values) for arm, values in trajectory.joint_names.items()}
            grippers = (
                None
                if trajectory.gripper_positions is None
                else {arm: np.asarray(values) for arm, values in trajectory.gripper_positions.items()}
            )
            count = int(trajectory.waypoint_count)
        if not set(positions).issubset(self.arms):
            raise ValueError("trajectory contains an unavailable arm")
        for arm, trajectory_names in names.items():
            if tuple(trajectory_names) != tuple(state.joint_names[arm]):
                raise ValueError(f"trajectory joint_names do not match arm {arm!r}")
        measured = np.asarray(state.joint_positions["primary"], dtype=np.float64)
        first = np.asarray(positions["primary"][0], dtype=np.float64)
        if np.max(np.abs(measured - np.asarray(trajectory.expected_start.joint_positions["primary"]))) > STALE_START_TOLERANCE_RAD:
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                status=ExecutionStatus.STALE_PLAN,
                error=ApiError(ErrorCode.STALE_PLAN, "trajectory expected_start does not match the measured state"),
            )
        if np.max(np.abs(measured - first)) > STALE_START_TOLERANCE_RAD:
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                status=ExecutionStatus.STALE_PLAN,
                error=ApiError(ErrorCode.STALE_PLAN, "trajectory first waypoint is not at the measured state"),
            )
        final: Observation | None = None
        steps = 0
        for waypoint in range(count):
            target = np.asarray(positions["primary"][waypoint], dtype=np.float64)
            gripper = None if grippers is None else float(grippers["primary"][waypoint])
            assert self._codec is not None
            self._codec.apply(target, gripper)
            self._advance(TICKS_PER_CONTROL)
            steps += 1
        # Settle on the last waypoint: the drive servo needs a few periods to arrive.
        last = np.asarray(positions["primary"][-1], dtype=np.float64)
        assert self._codec is not None
        error = float(np.max(np.abs(self._codec.joint_positions() - last)))
        monitor = TrajectorySettleMonitor(error, base_steps=10, max_steps=30, progress_window=5)
        while error > self.settle_tolerance_rad:
            if monitor.should_stop_for_stall():
                break
            self._advance(TICKS_PER_CONTROL)
            steps += 1
            error = float(np.max(np.abs(self._codec.joint_positions() - last)))
            monitor.record_step(error)
        final = self.get_observation()
        converged = error <= self.settle_tolerance_rad
        return ExecutionResult(
            ok=converged,
            steps_executed=steps,
            status=ExecutionStatus.SUCCESS if converged else ExecutionStatus.CONTROLLER_FAILED,
            final_observation=final,
            error=None if converged else ApiError(
                ErrorCode.CONTROLLER_FAILED,
                f"joint error {error:.4f} rad exceeds the {self.settle_tolerance_rad:.3f} rad settle tolerance",
            ),
            final_errors={"primary": error},
            diagnostics={"joint_error_rad": error},
        )

    def set_gripper(self, position: float, *, arm: str = "primary") -> ExecutionResult:
        if arm not in self.arms:
            raise ValueError(f"unknown arm {arm!r}")
        value = float(position)
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(ErrorCode.INVALID_REQUEST, "gripper position must be in [0, 1]"),
            )
        assert self._codec is not None
        plant = self._require_plant()
        self._codec.apply_gripper(value)
        # piston 0 = open, piston 0.012 = closed
        target_m = (1.0 - value) * JAW_STROKE_M
        history: list[tuple[float, float]] = []  # (time, jaw_m)
        deadline = float(plant.time) + JAW_RAMP_TIMEOUT_S
        steps = 0
        while float(plant.time) < deadline:
            self._advance(TICKS_PER_CONTROL)
            steps += 1
            jam = float(plant.jaw_position())
            history.append((float(plant.time), jam))
            # free travel: the piston has arrived
            if abs(jam - target_m) <= 5e-4:
                break
            # blocked travel (closing on the casting): the piston has stalled
            cutoff = float(plant.time) - JAW_STALL_WINDOW_S
            previous = next((sample for sample in reversed(history) if sample[0] <= cutoff), None)
            ramp = plant.jaw_ramp
            ramp_done = ramp is None or float(plant.data.time) >= ramp[2] + ramp[3]
            if ramp_done and previous is not None and abs(jam - previous[1]) < JAW_STALL_M:
                break
        return ExecutionResult(
            ok=True,
            steps_executed=steps,
            status=ExecutionStatus.SUCCESS,
            final_observation=self.get_observation(),
            diagnostics={"jaw_position_m": float(plant.jaw_position()), "target_m": target_m},
        )

    # ------------------------------------------------------------------ embodiment extensions
    def get_base_pose(self) -> tuple[float, float, float]:
        """Public base pose (x, y, yaw) in the scene frame.

        Fixed-base returns the calibrated (0, 0, 0): the chassis is never driven. The
        mobile mode integrates the commanded chassis odometry; the plant's ``base_true``
        is scorer-internal ground truth and is never exposed here.
        """
        self._require_plant()
        if self._fixed_base:
            return 0.0, 0.0, 0.0
        odom = np.asarray(self._base_odom, dtype=np.float64)
        return float(odom[0]), float(odom[1]), float(odom[2])

    def get_wrist_wrench(self) -> dict[str, tuple[float, ...]]:
        """Left-wrist 6-axis F/T reading (N, N*m) from the onboard sensor rig."""
        plant = self._require_plant()
        prop = self._runtime[1].get_proprioception(plant)
        return {
            "force_N": tuple(float(v) for v in np.asarray(prop["ft_force_N"], float)),
            "torque_Nm": tuple(float(v) for v in np.asarray(prop["ft_torque_Nm"], float)),
            "t_s": float(prop.get("ft_sample_t", prop["t"])),
        }

    def get_torso_state(self) -> dict[str, tuple[float, ...]]:
        """Measured lifter joints (rad) and torso pitch sum from the joint encoders."""
        plant = self._require_plant()
        prop = self._runtime[1].get_proprioception(plant)
        index = {n: i for i, n in enumerate(prop["joint_names"])}
        lifter = tuple(float(prop["qpos"][index[n]]) for n in LIFTER_JOINT_NAMES)
        return {"lifter_rad": lifter, "pitch_sum_rad": (float(sum(lifter)),)}

    def _current_lifter(self) -> float:
        plant = self._require_plant()
        return float(
            np.mean([plant.data.qpos[plant.model.joint(n).qposadr[0]] for n in LIFTER_JOINT_NAMES])
        )

    def navigate_to_pose(
        self,
        x: float,
        y: float,
        yaw: float | None = None,
        *,
        tolerance_m: float = 0.02,
        tolerance_rad: float = 0.05,
        max_moves: int = 6,
    ) -> ExecutionResult:
        """Drive the mobile base to (x, y, yaw) in the scene frame (closed loop)."""
        plant = self._require_plant()
        if self._fixed_base:
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(
                    ErrorCode.UNSUPPORTED,
                    "fixed-base benchmark: chassis_drive is disabled (base must stay at (0, 0, 0))",
                ),
            )
        if self._desk_contains(x, y):
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(
                    ErrorCode.INVALID_REQUEST,
                    f"base target ({float(x):.3f}, {float(y):.3f}) is inside the desk footprint "
                    f"{self.desk_bounds()}; stances must stay outside the desk",
                ),
            )
        steps = 0
        for _ in range(int(max_moves)):
            bx, by, byaw = self.get_base_pose()
            dx_w, dy_w = float(x) - bx, float(y) - by
            dyaw = 0.0 if yaw is None else wrap_angle(float(yaw) - byaw)
            c, s = math.cos(byaw), math.sin(byaw)
            dx_b = c * dx_w + s * dy_w
            dy_b = -s * dx_w + c * dy_w
            if math.hypot(dx_w, dy_w) <= tolerance_m and abs(dyaw) <= tolerance_rad:
                return ExecutionResult(
                    ok=True, steps_executed=steps, status=ExecutionStatus.SUCCESS,
                    final_observation=self.get_observation(),
                    diagnostics={"base_pose": self.get_base_pose()},
                )
            result = plant.chassis_drive(dx_b, dy_b, dyaw)
            # Integrate the returned odometry (the commanded increment, radians) into
            # the public base pose; ground truth lives in the scorer-internal base_true.
            increment = np.asarray(
                (result or {}).get("odometry", (dx_b, dy_b, dyaw)), dtype=np.float64
            )
            composed = self._pose2(*self._base_odom) @ self._pose2(
                float(increment[0]), float(increment[1]), float(increment[2])
            )
            self._base_odom = np.array(
                [composed[0, 3], composed[1, 3], math.atan2(composed[1, 0], composed[0, 0])]
            )
            steps += 1
        bx, by, byaw = self.get_base_pose()
        ok = math.hypot(float(x) - bx, float(y) - by) <= max(tolerance_m, 0.05)
        return ExecutionResult(
            ok=ok,
            steps_executed=steps,
            status=ExecutionStatus.SUCCESS if ok else ExecutionStatus.TIMEOUT,
            final_observation=self.get_observation(),
            diagnostics={"base_pose": (bx, by, byaw)},
        )

    def _torso_height(self, qpos: np.ndarray) -> float:
        import mujoco

        plant = self._require_plant()
        data = mujoco.MjData(plant.model)
        data.qpos[:] = np.asarray(qpos, dtype=np.float64)
        mujoco.mj_forward(plant.model, data)
        return float(data.body("waist_yaw_link").xpos[2])

    def move_torso(
        self,
        target: float | object,
        *,
        tolerance_m: float = 0.005,
        max_steps: int = 40,
    ) -> ExecutionResult:
        """Servo the lifter to a torso height [m] (float) or explicit joint targets (3-vector)."""
        plant = self._require_plant()
        assert self._codec is not None
        if isinstance(target, (int, float)) and not isinstance(target, bool):
            desired = float(target)
            # calibrate height = f(s) on q=(s, s, s), s in [0, 0.35]
            q0 = np.asarray(plant.data.qpos, dtype=np.float64).copy()
            adr = [plant.model.joint(n).qposadr[0] for n in LIFTER_JOINT_NAMES]
            grid = np.linspace(0.0, 0.35, 15)
            heights, cand = [], []
            for s in grid:
                q = q0.copy()
                for a in adr:
                    q[a] = s
                heights.append(self._torso_height(q))
                cand.append(s)
            heights = np.asarray(heights)
            if desired < float(heights.min()) - 1e-3 or desired > float(heights.max()) + 1e-3:
                return ExecutionResult(
                    ok=False, steps_executed=0,
                    error=ApiError(ErrorCode.INVALID_REQUEST,
                                   f"torso height {desired:.3f} m outside [{heights.min():.3f}, {heights.max():.3f}]"),
                )
            order = np.argsort(heights)
            s_target = float(np.interp(desired, heights[order], np.asarray(cand)[order]))
            targets = np.full(len(LIFTER_JOINT_NAMES), s_target)
        else:
            targets = np.asarray(target, dtype=np.float64).reshape(len(LIFTER_JOINT_NAMES))
            if not np.all(np.isfinite(targets)):
                return ExecutionResult(
                    ok=False, steps_executed=0,
                    error=ApiError(ErrorCode.INVALID_REQUEST, "lifter targets must be finite"),
                )
            desired = None
        if abs(float(np.sum(targets))) > LIFTER_COMMAND_LIMIT_RAD:
            return ExecutionResult(
                ok=False, steps_executed=0,
                error=ApiError(
                    ErrorCode.INVALID_REQUEST,
                    f"torso pitch |sum(lifter)|={np.degrees(abs(float(np.sum(targets)))):.1f} deg "
                    f"exceeds the {np.degrees(LIFTER_COMMAND_LIMIT_RAD):.1f} deg command limit",
                ),
            )
        actuators = [plant.model.actuator(f"s2_{name}").id for name in LIFTER_JOINT_NAMES]
        limits = plant.model.actuator_ctrlrange[actuators]
        if np.any(targets < limits[:, 0]) or np.any(targets > limits[:, 1]):
            return ExecutionResult(
                ok=False, steps_executed=0,
                error=ApiError(ErrorCode.INVALID_REQUEST, "lifter target exceeds an actuator range"),
            )
        for actuator, value in zip(actuators, targets):
            plant.set_controls(int(actuator), float(value))
        steps = 0
        measured = np.asarray(targets, dtype=np.float64)
        for steps in range(1, int(max_steps) + 1):
            self._advance(TICKS_PER_CONTROL)
            measured = np.array(
                [plant.data.qpos[plant.model.joint(n).qposadr[0]] for n in LIFTER_JOINT_NAMES]
            )
            if np.max(np.abs(measured - targets)) <= 0.01:
                break
        converged = bool(np.max(np.abs(measured - targets)) <= 0.01)
        return ExecutionResult(
            ok=converged,
            steps_executed=steps,
            status=ExecutionStatus.SUCCESS if converged else ExecutionStatus.CONTROLLER_FAILED,
            final_observation=self.get_observation(),
            error=None if converged else ApiError(
                ErrorCode.CONTROLLER_FAILED,
                f"lifter did not converge (targets {np.round(targets, 3).tolist()}, "
                f"measured {np.round(measured, 3).tolist()})",
            ),
            diagnostics={"lifter_targets": targets.tolist(), "torso_height_m": self._torso_height(plant.data.qpos)},
        )

    def move_observed(
        self, target_pose: Pose, points: np.ndarray, *, linear: bool,
        payload_pose: Pose | None, max_steps: int, check_clearance: bool,
        pregrasp_seed: tuple[float, ...] | None = None,
    ) -> ExecutionResult:
        """Execute through the Gate drivers seeded by calibrated encoder state."""
        from cap_harness.geometry import pose_to_matrix
        from cap_harness.tabletop_s2.drivers import FixedRobotDrivers

        plant = self._require_plant()
        driver = FixedRobotDrivers(self)
        driver.public_qpos = self.encoder_qpos()
        driver.max_steps = max_steps
        driver.transit_seed = pregrasp_seed
        holding = payload_pose is not None
        if holding:
            pose = pose_to_matrix(payload_pose)
            offset = int(plant.model.joint("workpiece_free").qposadr[0])
            driver.public_qpos[offset:offset + 3] = pose[:3, 3]
            driver.public_qpos[offset + 3:offset + 7] = payload_pose.quaternion_wxyz
        driver.planner.use_observed_scene(points, driver.public_qpos, holding=holding)
        target = pose_to_matrix(target_pose)
        if linear:
            driver.move_line_10dof(target, holding=holding, check_clearance=check_clearance)
        else:
            driver.transit(target, holding=holding)
        if driver.execution is not None:
            return driver.execution
        return ExecutionResult(
            ok=False, steps_executed=0,
            error=driver.failure or ApiError(ErrorCode.EXECUTION_FAILED, "10-DoF motion did not start"),
        )

    def execute_synchronized(
        self,
        waypoints: np.ndarray,
        *,
        settle_tolerance_rad: float | None = None,
        on_tick: Callable[[np.ndarray], None] | None = None,
        max_steps: int | None = None,
    ) -> ExecutionResult:
        """Adapter-internal 10-DoF synchronized trajectory: 7 left-arm joints + 3 lifter joints.

        Every control period commands both groups together (the fixed-robot spec's 10-DoF
        joint execution); not part of the public tool surface -- the LLM programs still use
        the 7-DoF ArmCommand plus the ``move_torso`` extension.
        """
        plant = self._require_plant()
        assert self._codec is not None
        path = np.asarray(waypoints, dtype=np.float64)
        if path.ndim != 2 or path.shape[1] != 10 or path.shape[0] == 0:
            raise ValueError("execute_synchronized expects an (N, 10) waypoint array")
        if not np.all(np.isfinite(path)):
            raise ValueError("synchronized waypoints must be finite")
        lifter_actuators = [
            int(plant.model.actuator(f"s2_{name}").id) for name in LIFTER_JOINT_NAMES
        ]

        def advance_period(reference: np.ndarray) -> None:
            if on_tick is None:
                self._advance(TICKS_PER_CONTROL)
                return
            for _ in range(TICKS_PER_CONTROL):
                self._advance(1)
                on_tick(reference)

        steps = 0
        for row in path:
            self._codec.apply(row[:7])
            for actuator, value in zip(lifter_actuators, row[7:10]):
                plant.set_controls(actuator, float(value))
            advance_period(row)
            steps += 1
        tolerance = self.settle_tolerance_rad if settle_tolerance_rad is None else float(settle_tolerance_rad)
        target = path[-1]
        error = max(
            float(np.max(np.abs(self._codec.joint_positions() - target[:7]))),
            float(np.max(np.abs(
                [plant.data.qpos[plant.model.joint(n).qposadr[0]] for n in LIFTER_JOINT_NAMES]
                - target[7:10]
            ))),
        )
        monitor = TrajectorySettleMonitor(error, base_steps=8, max_steps=24, progress_window=4)
        while error > tolerance:
            if monitor.should_stop_for_stall() or (max_steps is not None and steps >= max_steps):
                break
            advance_period(target)
            steps += 1
            error = max(
                float(np.max(np.abs(self._codec.joint_positions() - target[:7]))),
                float(np.max(np.abs(
                    [plant.data.qpos[plant.model.joint(n).qposadr[0]] for n in LIFTER_JOINT_NAMES]
                    - target[7:10]
                ))),
            )
            monitor.record_step(error)
        converged = error <= tolerance
        return ExecutionResult(
            ok=converged,
            steps_executed=steps,
            status=ExecutionStatus.SUCCESS if converged else ExecutionStatus.CONTROLLER_FAILED,
            final_observation=self.get_observation(),
            error=None if converged else ApiError(
                ErrorCode.CONTROLLER_FAILED,
                f"10-DoF joint error {error:.4f} rad exceeds the {tolerance:.3f} rad tolerance",
            ),
            final_errors={"primary": error},
            diagnostics={"joint_error_rad": error},
        )

    def reset_torso(self) -> ExecutionResult:
        return self.move_torso(np.zeros(len(LIFTER_JOINT_NAMES), dtype=np.float64))

    def look_at(self, x: float, y: float, z: float) -> ExecutionResult:
        """Aim the head camera at a base-frame point (2-joint Gauss-Newton on the FK)."""
        import mujoco

        plant = self._require_plant()
        yaw_joint = plant.model.joint("head_yaw_joint")
        pitch_joint = plant.model.joint("head_pitch_joint")
        yaw_act = plant.model.actuator("s2_head_yaw_joint").id
        pitch_act = plant.model.actuator("s2_head_pitch_joint").id
        yaw = float(plant.data.qpos[yaw_joint.qposadr[0]])
        pitch = float(plant.data.qpos[pitch_joint.qposadr[0]])
        data = mujoco.MjData(plant.model)

        def forward(y: float, p: float) -> tuple[np.ndarray, np.ndarray]:
            data.qpos[:] = plant.data.qpos
            data.qpos[yaw_joint.qposadr[0]] = y
            data.qpos[pitch_joint.qposadr[0]] = p
            mujoco.mj_forward(plant.model, data)
            cam = data.cam(HEAD_CAMERA)
            # MuJoCo cameras look along their local -z.
            return np.asarray(cam.xpos, float), -np.asarray(cam.xmat.reshape(3, 3)[:, 2], float)

        target = np.array([float(x), float(y), float(z)], dtype=np.float64)
        for _ in range(24):
            cam_pos, forward_dir = forward(yaw, pitch)
            to_target = target - cam_pos
            to_target /= max(np.linalg.norm(to_target), 1e-9)
            error = to_target - forward_dir
            if np.linalg.norm(error) < 1e-3:
                break
            eps = 1e-3
            jac = np.zeros((3, 2))
            for k, (dy, dp) in enumerate(((eps, 0.0), (0.0, eps))):
                _, f2 = forward(yaw + dy, pitch + dp)
                jac[:, k] = (f2 - forward_dir) / eps
            delta, *_ = np.linalg.lstsq(jac, error, rcond=None)
            yaw += float(np.clip(delta[0], -0.3, 0.3))
            pitch += float(np.clip(delta[1], -0.3, 0.3))
        yaw = float(np.clip(yaw, yaw_joint.range[0], yaw_joint.range[1]))
        pitch = float(np.clip(pitch, pitch_joint.range[0], pitch_joint.range[1]))
        plant.set_controls(int(yaw_act), yaw)
        plant.set_controls(int(pitch_act), pitch)
        self._advance(int(round(0.3 / SCHEDULER_DT_S)))
        return ExecutionResult(
            ok=True,
            steps_executed=1,
            status=ExecutionStatus.SUCCESS,
            final_observation=self.get_observation(),
            diagnostics={"head_yaw_rad": yaw, "head_pitch_rad": pitch},
        )

    # ------------------------------------------------------------------ lifecycle
    @property
    def native_env(self) -> Any:
        return self._require_plant()

    def close(self) -> None:
        if self._plant is not None:
            try:
                self._plant.close()
            finally:
                self._plant = None
