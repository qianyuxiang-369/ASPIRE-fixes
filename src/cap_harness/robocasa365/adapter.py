"""Typed, frame-explicit adapter for RoboCasa365 kitchen manipulation tasks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
import importlib
import json
import math
import os
import tempfile
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from cap_harness.contracts import (
    ArmCommand,
    CameraObservation,
    ExecutionResult,
    Observation,
    Pose,
    RobotAction,
    RobotPlanningContext,
    RobotState,
    StepResult,
    SynchronizedTrajectory,
    TaskContext,
    Trajectory,
    TrajectorySettleMonitor,
    TRAJECTORY_MAX_SETTLE_STEPS,
)
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.geometry import invert_transform, matrix_to_pose
from cap_harness.robocasa365.codec import RoboCasa365ActionCodec
from cap_harness.robocasa365.registry import RoboCasa365TaskMetadata, RoboCasa365TaskRegistry

SNAPSHOT_SCHEMA_VERSION = 2
"""On-disk episode snapshot format; bump on any breaking layout change.

v2 stores the UNCOMPILED MJCF (``env.model.get_xml()``) plus the simulator's
``ctrl`` and ``qacc_warmstart`` so a restored episode reproduces the fresh
``env.reset()`` dynamics (v1 restored the compiled model and dropped those
fields, which ran the robot at a different effective mass: 153.34 kg observed
vs the original 1.33 kg chassis)."""

PANDA_JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
TRAJECTORY_TOLERANCE_RAD = 0.01
TRAJECTORY_START_TOLERANCE_RAD = 0.02
TRAJECTORY_MAX_STEPS_PER_WAYPOINT = 120
TRAJECTORY_MAX_JOINT_STEP_RAD = 0.045
TRAJECTORY_MAX_STRIDE = 2
TRAJECTORY_STRIDE_MIN_WAYPOINTS = 25
TRAJECTORY_FINE_TAIL_WAYPOINTS = 6
TRAJECTORY_SETTLE_MAX_STEPS = 120
TRAJECTORY_SETTLE_BASE_STEPS = 12
TORSO_MAX_STEP_M = 0.05
"""Per-tick height delta ceiling of the torso's JOINT_POSITION controller
(input in [-1, 1] scales to +/- this many meters of joint motion per tick)."""
_EEF_TO_HAND_ROTATION = np.array(
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)


def _transform(rotation: Any, position: Any) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    result[:3, 3] = np.asarray(position, dtype=np.float64).reshape(3)
    return result


def _metric_depth(sim: Any, depth: np.ndarray) -> np.ndarray:
    extent = float(sim.model.stat.extent)
    near = float(sim.model.vis.map.znear) * extent
    far = float(sim.model.vis.map.zfar) * extent
    return near / (1.0 - depth * (1.0 - near / far))


def _wrap_angle(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _sha256_array(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _json_scalar(value: Any) -> Any:
    """ep_meta carries numpy scalars that json.dumps refuses; normalize them."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _planar_transform(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [c, -s, 0.0, x],
            [s, c, 0.0, y],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _planar_pose_of(transform: np.ndarray) -> tuple[float, float, float]:
    return (
        float(transform[0, 3]),
        float(transform[1, 3]),
        float(math.atan2(transform[1, 0], transform[0, 0])),
    )


class RoboCasa365Adapter:
    """Normalize RoboCasa365 (`PandaOmron`) without exposing native simulator state."""

    gripper_holds_intermediate = False

    BASE_FRAME = "robot0_base"
    ARM_ROOT_BODY = "robot0_link0"
    MOBILE_BASE_BODY = "mobilebase0_support"

    def __init__(
        self,
        *,
        registry: RoboCasa365TaskRegistry | None = None,
        env_factory: Callable[..., Any] | None = None,
        control_frequency: float = 20.0,
        camera_height: int = 512,
        camera_width: int = 800,
        horizon: int = 500,
        obj_instance_split: str | None = "target",
        split: str | None = None,
        init_mode: str = "saved",
        episode_cache_dir: str | Path | None = None,
        run_observer: Any | None = None,
    ) -> None:
        if camera_height <= 0 or camera_width <= 0 or horizon <= 0:
            raise ValueError("camera dimensions and horizon must be positive")
        if init_mode not in {"saved", "seeded"}:
            raise ValueError("init_mode must be 'saved' or 'seeded'")
        if split not in {None, "target", "pretrain"}:
            raise ValueError("split must be None, 'target', or 'pretrain'")
        self.registry = registry or RoboCasa365TaskRegistry()
        self._env_factory = env_factory
        self.control_frequency = float(control_frequency)
        if not np.isfinite(self.control_frequency) or self.control_frequency <= 0:
            raise ValueError("control_frequency must be positive and finite")
        self.control_period_s = 1.0 / self.control_frequency
        self.camera_height = int(camera_height)
        self.camera_width = int(camera_width)
        self.horizon = int(horizon)
        self.obj_instance_split = obj_instance_split
        self.split = split
        self.init_mode = init_mode
        self.episode_cache_dir = Path(episode_cache_dir) if episode_cache_dir is not None else None
        self.controller = "JOINT_POSITION"
        self._run_observer = run_observer
        self._protocol_evaluator: Any | None = None
        self._env: Any | None = None
        self._metadata: RoboCasa365TaskMetadata | None = None
        self._task_context: TaskContext | None = None
        self._raw_observation: Mapping[str, Any] | None = None
        self._codec: RoboCasa365ActionCodec | None = None
        self._action_bounds: tuple[np.ndarray, np.ndarray] | None = None
        self._elapsed_steps = 0
        self._seed: int | None = None
        self._episode_fingerprint: dict[str, Any] | None = None
        self._success_observed_step: int | None = None
        self._gripper_targets: dict[str, float] = {}
        self._joint_targets: dict[str, np.ndarray] = {}
        self._torso_qpos_addr: int | None = None
        self._torso_range: tuple[float, float] | None = None
        self._torso_home: float | None = None
        self._world_from_odom = np.eye(4, dtype=np.float64)
        self._odom_from_world = np.eye(4, dtype=np.float64)
        self._last_reward: float | None = None
        self._last_terminated = False
        self._last_truncated = False
        self._closed = False

    @property
    def embodiment(self) -> str:
        return "robocasa365"

    @property
    def current_time_s(self) -> float:
        return self._elapsed_steps * self.control_period_s

    def get_planning_context(self) -> RobotPlanningContext:
        """Return calibrated Panda chain rooted at the arm pedestal without task state."""
        return RobotPlanningContext(
            embodiment=self.embodiment,
            model="panda",
            joint_names={"primary": PANDA_JOINT_NAMES},
            base_transforms={"primary": np.eye(4, dtype=np.float64)},
            end_effector_links={"primary": "panda_hand"},
        )

    @property
    def native_env(self) -> Any:
        """Runtime-only native environment; never registered with generated programs."""
        return self._require_env()

    def bind_protocol_evaluator(self, evaluator: Any) -> None:
        if self._env is None:
            raise RuntimeError("reset() must be called before binding an evaluator")
        if self._protocol_evaluator is not None:
            raise RuntimeError("a protocol evaluator is already bound")
        if not callable(getattr(evaluator, "after_step", None)):
            raise ValueError("protocol evaluator must define after_step()")
        self._protocol_evaluator = evaluator

    @property
    def metadata(self) -> RoboCasa365TaskMetadata:
        if self._metadata is None:
            raise RuntimeError("reset() must be called before task metadata is available")
        return self._metadata

    @property
    def arms(self) -> tuple[str, ...]:
        return self.metadata.arms

    @property
    def action_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self._action_bounds is None:
            raise RuntimeError("reset() must be called before action bounds are available")
        return self._action_bounds[0].copy(), self._action_bounds[1].copy()

    def _require_env(self) -> Any:
        if self._env is None:
            raise RuntimeError("reset() must be called before using the RoboCasa365 adapter")
        return self._env

    def _build_controller_config(self) -> dict[str, Any]:
        controllers = importlib.import_module("robosuite.controllers")
        composite = controllers.load_composite_controller_config(robot="PandaOmron")
        joint_pos = controllers.load_part_controller_config(default_controller=self.controller)
        joint_pos["gripper"] = {"type": "GRIP"}
        composite["body_parts"]["right"] = joint_pos
        composite.setdefault("composite_controller_specific_configs", {})[
            "body_part_ordering"
        ] = ["right", "right_gripper", "base", "torso"]
        composite["body_parts"]["base"]["type"] = "JOINT_VELOCITY_LEGACY"
        return composite

    def _make_environment(self, metadata: RoboCasa365TaskMetadata, seed: int) -> Any:
        if self._env_factory is not None:
            return self._env_factory(metadata, seed)
        importlib.import_module("robocasa")
        suite = importlib.import_module("robosuite")
        controller_cfg = self._build_controller_config()
        kwargs: dict[str, Any] = {
            "robots": list(metadata.robots),
            "controller_configs": controller_cfg,
            "initialization_noise": None,
            "has_renderer": False,
            "has_offscreen_renderer": True,
            "use_camera_obs": True,
            "use_object_obs": True,
            "camera_names": list(metadata.camera_names),
            "camera_heights": self.camera_height,
            "camera_widths": self.camera_width,
            "camera_depths": True,
            "control_freq": self.control_frequency,
            "horizon": self.horizon,
            "ignore_done": False,
            "reward_shaping": True,
            "seed": seed,
            "translucent_robot": False,
        }
        if self.obj_instance_split is not None or self.split is not None:
            kwargs["obj_instance_split"] = self._resolved_obj_instance_split()
        if self.split == "target":
            # Mirror robocasa.utils.env_utils.create_env(split="target"): the ten
            # target kitchens as explicit (layout, style) pairs, layout_ids and
            # style_ids unset.
            kwargs["layout_and_style_ids"] = list(zip(range(1, 11), range(1, 11)))
        elif self.split == "pretrain":
            # create_env(split="pretrain"): the 2500 pretraining kitchens.
            kwargs["layout_ids"] = -2
            kwargs["style_ids"] = -2
        return suite.make(metadata.environment, **kwargs)

    def _resolved_obj_instance_split(self) -> str | None:
        if self.split == "target":
            return "target"
        if self.split == "pretrain":
            return "pretrain"
        return self.obj_instance_split

    def reset(
        self,
        task_ref: str | tuple[str, int] | RoboCasa365TaskMetadata,
        seed: int,
    ) -> Observation:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        metadata = self.registry.resolve(task_ref)
        self._close_environment()
        np.random.seed(seed)
        self._seed = seed
        self._env = self._make_environment(metadata, seed)
        self._closed = False
        self._metadata = metadata
        self._episode_fingerprint = None
        self._success_observed_step = None
        restored = False
        if self.init_mode == "saved":
            snapshot = self._load_snapshot(metadata, seed)
            if snapshot is not None:
                self._apply_snapshot(snapshot)
                restored = True
        if not restored:
            self._raw_observation = self._env.reset()
            if self.init_mode == "saved" and self.episode_cache_dir is not None:
                self._store_snapshot(metadata, seed)
        if self._episode_fingerprint is None:
            self._episode_fingerprint = self._live_episode_fingerprint()
        self._capture_odom_origin()
        self._resolve_torso()
        self._elapsed_steps = 0
        self._last_reward = None
        self._last_terminated = False
        self._last_truncated = False
        self._task_context = TaskContext(
            suite=metadata.suite_name,
            task_id=metadata.task_id,
            task_name=metadata.task_name,
            language=self._episode_language(metadata),
            family=metadata.family,
            metadata={"task_ref": metadata.task_ref, "environment": metadata.environment},
        )
        self._action_bounds = tuple(
            np.asarray(value, dtype=np.float64).copy() for value in self._env.action_spec
        )
        self._codec = self._build_codec()
        self._gripper_targets = {"primary": self._measured_gripper(0)}
        state = self.get_robot_state()
        self._joint_targets = {"primary": np.array(state.joint_positions["primary"], copy=True)}
        observation = self.get_observation()
        if self._run_observer is not None:
            self._run_observer.on_reset(observation, metadata.to_manifest_record())
        return observation

    def _capture_odom_origin(self) -> None:
        env = self._require_env()
        try:
            world_from_base = self._body_transform(env.sim, self.MOBILE_BASE_BODY)
        except Exception:
            world_from_base = self._body_transform(env.sim, self.BASE_FRAME)
        x, y, yaw = _planar_pose_of(world_from_base)
        self._world_from_odom = _planar_transform(x, y, yaw)
        self._odom_from_world = invert_transform(self._world_from_odom)

    # ------------------------------------------------------------- episode snapshots
    def _snapshot_path(self, metadata: RoboCasa365TaskMetadata, seed: int) -> Path:
        """Episode snapshots are keyed by split as well: different distributions
        must never share a restored episode."""
        split_key = self.split or "default"
        return (
            self.episode_cache_dir
            / split_key
            / metadata.suite_name
            / f"task_{metadata.task_id:02d}"
            / f"seed_{seed:05d}.npz"
        )

    def _load_snapshot(
        self, metadata: RoboCasa365TaskMetadata, seed: int
    ) -> dict[str, Any] | None:
        if self.episode_cache_dir is None:
            return None
        path = self._snapshot_path(metadata, seed)
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            stored_version = int(data["schema_version"])
            if stored_version != SNAPSHOT_SCHEMA_VERSION:
                # Old v1 snapshots ran the chassis at the wrong effective mass
                # (153.34 kg observed vs the original 1.33 kg). Refuse them
                # explicitly instead of silently restoring corrupted physics:
                # archive and delete the cache to regenerate v2 episodes.
                raise RuntimeError(
                    f"episode snapshot {path} has schema {stored_version}, expected "
                    f"{SNAPSHOT_SCHEMA_VERSION}; v1 snapshots carry a sampled-physics "
                    "defect (wrong effective chassis mass). Archive the episode cache "
                    "directory and re-run so v2 snapshots are generated from scratch."
                )
            return {
                "model_xml": str(data["model_xml"]),
                "state_flattened": np.asarray(data["state_flattened"], dtype=np.float64),
                "ctrl": np.asarray(data["ctrl"], dtype=np.float64),
                "qacc_warmstart": np.asarray(data["qacc_warmstart"], dtype=np.float64),
                "ep_meta": json.loads(str(data["ep_meta_json"])),
                "fingerprint": json.loads(str(data["fingerprint_json"])),
            }

    def _apply_snapshot(self, snapshot: Mapping[str, Any]) -> None:
        """Restore an episode exactly, mirroring robocasa's official
        ``playback_dataset_hdf5.reset_to`` sequence plus the v2 physics-state
        fields. Restoring only the simulator state is not enough: ``target_fixture``
        and friends are Python attributes re-established through the saved
        ``ep_meta`` during the soft reset, and ``ctrl``/``qacc_warmstart`` decide
        the first solver transient (without them a restored episode ran at a
        different effective chassis mass than a fresh reset)."""
        env = self._require_env()
        env.set_ep_meta(snapshot["ep_meta"])
        env.reset()
        xml = env.edit_model_xml(snapshot["model_xml"])
        env.reset_from_xml_string(xml)
        env.sim.reset()
        env.sim.set_state_from_flattened(snapshot["state_flattened"])
        # Restore the solver's starting fields. They are re-applied AFTER
        # sim.forward() too: forward() re-solves and overwrites
        # qacc_warmstart with its own output, so a single pre-forward write
        # would leave the first control tick starting from a different
        # warm-start than a fresh env.reset() (measured: 0.579 residual in
        # qacc_warmstart, ~1e-5 qvel drift on the first step).
        env.sim.data.ctrl[:] = snapshot["ctrl"]
        env.sim.data.qacc_warmstart[:] = snapshot["qacc_warmstart"]
        env.sim.forward()
        env.sim.data.ctrl[:] = snapshot["ctrl"]
        env.sim.data.qacc_warmstart[:] = snapshot["qacc_warmstart"]
        update_state = getattr(env, "update_state", None)
        if callable(update_state):
            update_state()
        live_qpos_hash = _sha256_array(np.asarray(env.sim.data.qpos))
        stored_qpos_hash = str(snapshot["fingerprint"]["qpos_sha256"])
        if live_qpos_hash != stored_qpos_hash:
            raise RuntimeError(
                "episode snapshot restore integrity check failed: restored qpos "
                f"hash {live_qpos_hash} != stored {stored_qpos_hash}"
            )
        self._raw_observation = env._get_observations(force_update=True)
        self._episode_fingerprint = dict(snapshot["fingerprint"])

    def _store_snapshot(self, metadata: RoboCasa365TaskMetadata, seed: int) -> None:
        env = self._require_env()
        path = self._snapshot_path(metadata, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        fingerprint = self._live_episode_fingerprint()
        # Prefer the UNCOMPILED MJCF (env.model, a robosuite MJCF object): the
        # compiled sim.model XML serialises the sampled model, and re-compiling
        # it changed the effective chassis mass on restore (153.34 vs 1.33 kg).
        # The fake env used in unit tests has no env.model, so fall back to the
        # compiled XML there.
        source_model = getattr(env, "model", None)
        source_get_xml = getattr(source_model, "get_xml", None)
        model_xml = (
            source_get_xml()
            if callable(source_get_xml)
            else env.sim.model.get_xml()
        )
        # Write-then-rename: two processes racing to create the same episode
        # (a multi-worker first sweep of one seed) must both leave a valid file,
        # never a half-written one another process restores from.
        handle = tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=".episode-", suffix=".npz", delete=False
        )
        try:
            with handle:
                np.savez_compressed(
                    handle,
                    schema_version=np.int64(SNAPSHOT_SCHEMA_VERSION),
                    model_xml=model_xml,
                    state_flattened=np.asarray(env.sim.get_state().flatten(), dtype=np.float64),
                    ctrl=np.asarray(env.sim.data.ctrl, dtype=np.float64),
                    qacc_warmstart=np.asarray(env.sim.data.qacc_warmstart, dtype=np.float64),
                    ep_meta_json=json.dumps(env.get_ep_meta(), sort_keys=True),
                    fingerprint_json=json.dumps(fingerprint, sort_keys=True),
                )
            os.replace(handle.name, path)
        except BaseException:
            Path(handle.name).unlink(missing_ok=True)
            raise
        self._episode_fingerprint = fingerprint

    def _live_episode_fingerprint(self) -> dict[str, Any]:
        """Identify the concrete episode (scene, fixtures, language, state) so
        two runs claiming the same (task, seed) can be compared for equality."""
        env = self._require_env()
        ep_meta = env.get_ep_meta()
        return {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "suite": self.metadata.suite_name,
            "task_id": self.metadata.task_id,
            "task_name": self.metadata.task_name,
            "seed": self._seed,
            "split": self.split,
            "init_mode": self.init_mode,
            "layout_id": _json_scalar(ep_meta.get("layout_id")),
            "style_id": _json_scalar(ep_meta.get("style_id")),
            "language": _json_scalar(ep_meta.get("lang")),
            "fixture_refs": {
                str(key): _json_scalar(value) for key, value in (ep_meta.get("fixture_refs") or {}).items()
            },
            "qpos_sha256": _sha256_array(np.asarray(env.sim.data.qpos)),
            "model_sha256": hashlib.sha256(env.sim.model.get_xml().encode("utf-8")).hexdigest(),
        }

    @property
    def success_observed_step(self) -> int | None:
        """First control tick whose state satisfied the official predicate."""
        return self._success_observed_step

    @property
    def torso_height(self) -> float | None:
        """Measured lifting-column height in meters (None if the model has no torso)."""
        if self._torso_qpos_addr is None:
            return None
        return self._torso_height()

    @property
    def platform_height(self) -> float | None:
        """Height of the ``robot0_base`` origin (arm pedestal) above the mobile
        base support, in meters. Scene points below ``-platform_height`` lie
        under this frame's origin at floor level -- the chassis / base-cabinet
        band for collision checks (the frame rides the lifting column)."""
        if self._env is None:
            return None
        sim = self._require_env().sim
        try:
            pedestal = self._body_transform(sim, self.ARM_ROOT_BODY)[2, 3]
            support = self._body_transform(sim, self.MOBILE_BASE_BODY)[2, 3]
        except Exception:
            return None
        return float(pedestal) - float(support)

    @property
    def episode_fingerprint(self) -> Mapping[str, object] | None:
        """Fingerprint of the active episode, for run artifacts and audits."""
        if self._episode_fingerprint is None:
            return None
        return MappingProxyType(self._episode_fingerprint)

    def _build_codec(self) -> RoboCasa365ActionCodec:
        env = self._require_env()
        robot = env.robots[0]
        composite = getattr(robot, "composite_controller", None)
        splits = getattr(composite, "_action_split_indexes", None)
        low, _ = self.action_bounds
        return RoboCasa365ActionCodec(
            self.arms,
            control_frequency=self.control_frequency,
            action_spec=self._action_bounds,
            split_indexes=splits,
            dimension=int(low.size),
        )

    def _episode_language(self, metadata: RoboCasa365TaskMetadata) -> str:
        env = self._require_env()
        get_ep_meta = getattr(env, "get_ep_meta", None)
        if callable(get_ep_meta):
            ep_meta = get_ep_meta()
            if isinstance(ep_meta, Mapping):
                lang = str(ep_meta.get("lang", "")).strip()
                if lang:
                    return lang
        return metadata.language

    @staticmethod
    def _gripper_qpos_indexes(robot: Any) -> Any:
        indexes = robot._ref_gripper_joint_pos_indexes
        if isinstance(indexes, Mapping):
            return indexes.get("right", next(iter(indexes.values())))
        return indexes

    @staticmethod
    def _grip_site(robot: Any) -> str:
        gripper = robot.gripper["right"] if isinstance(robot.gripper, Mapping) else robot.gripper
        return gripper.important_sites["grip_site"]

    @staticmethod
    def _body_transform(sim: Any, name: str) -> np.ndarray:
        return _transform(sim.data.get_body_xmat(name), sim.data.get_body_xpos(name))

    @staticmethod
    def _site_transform(sim: Any, name: str) -> np.ndarray:
        return _transform(sim.data.get_site_xmat(name), sim.data.get_site_xpos(name))

    @staticmethod
    def _camera_transform(sim: Any, name: str) -> np.ndarray:
        return _transform(sim.data.get_camera_xmat(name), sim.data.get_camera_xpos(name))

    def _primary_from_world(self) -> np.ndarray:
        sim = self._require_env().sim
        try:
            world_from_arm_root = self._body_transform(sim, self.ARM_ROOT_BODY)
        except Exception:
            world_from_arm_root = self._body_transform(sim, self.BASE_FRAME)
        return invert_transform(world_from_arm_root)

    def _camera_observation(self, name: str) -> CameraObservation:
        raw = self._raw_observation
        if raw is None:
            raise RuntimeError("reset() must be called before reading cameras")
        rgb = np.ascontiguousarray(np.asarray(raw[f"{name}_image"])[::-1])
        depth = np.asarray(raw[f"{name}_depth"], dtype=np.float64)
        if depth.ndim == 3:
            depth = depth[..., 0]
        depth = np.ascontiguousarray(depth[::-1])
        env = self._require_env()
        depth_m = _metric_depth(env.sim, depth)
        camera_id = env.sim.model.camera_name2id(name)
        fovy = float(env.sim.model.cam_fovy[camera_id])
        focal = 0.5 * rgb.shape[0] / np.tan(np.deg2rad(fovy) / 2.0)
        intrinsics = np.array(
            [
                [focal, 0.0, 0.5 * rgb.shape[1]],
                [0.0, focal, 0.5 * rgb.shape[0]],
                [0.0, 0.0, 1.0],
            ]
        )
        image_from_opengl = np.diag((1.0, -1.0, -1.0, 1.0))
        primary_from_camera = (
            self._primary_from_world() @ self._camera_transform(env.sim, name) @ image_from_opengl
        )
        return CameraObservation(
            rgb=rgb,
            depth_m=depth_m,
            intrinsics=intrinsics,
            frame=f"camera/{name}",
            camera_pose=matrix_to_pose(primary_from_camera, frame=self.BASE_FRAME),
            timestamp_s=self.current_time_s,
        )

    def _measured_gripper(self, index: int) -> float:
        env = self._require_env()
        robot = env.robots[index]
        qpos = np.asarray(env.sim.data.qpos[self._gripper_qpos_indexes(robot)])
        if qpos.size == 0:
            return 1.0
        return float(np.clip(qpos[0] / 0.04, 0.0, 1.0))

    def get_robot_state(self) -> RobotState:
        env = self._require_env()
        robot = env.robots[0]
        joints = np.asarray(robot._joint_positions, dtype=np.float64)
        velocities = np.asarray(robot._joint_velocities, dtype=np.float64)
        world_from_eef = self._site_transform(env.sim, self._grip_site(robot))
        eef_pose = matrix_to_pose(self._primary_from_world() @ world_from_eef, frame=self.BASE_FRAME)
        return RobotState(
            joint_positions={"primary": joints},
            joint_velocities={"primary": velocities},
            end_effector_poses={"primary": eef_pose},
            gripper_positions={"primary": self._measured_gripper(0)},
            base_frame=self.BASE_FRAME,
            joint_names={"primary": PANDA_JOINT_NAMES},
            timestamp_s=self.current_time_s,
            embodiment=self.embodiment,
        )

    def get_task_context(self) -> TaskContext:
        if self._task_context is None:
            raise RuntimeError("reset() must be called before reading task context")
        return self._task_context

    def get_observation(self) -> Observation:
        return Observation(
            cameras={name: self._camera_observation(name) for name in self.metadata.camera_names},
            robot_state=self.get_robot_state(),
            task_context=self.get_task_context(),
            timestamp_s=self.current_time_s,
        )

    def _step_native(
        self,
        action: RobotAction,
        *,
        base_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
        base_mode: float = -1.0,
        torso_delta: float = 0.0,
    ) -> StepResult:
        env = self._require_env()
        if action.embodiment != self.embodiment:
            raise ValueError(
                f"action embodiment {action.embodiment!r} does not match {self.embodiment!r}"
            )
        if self._codec is None:
            raise RuntimeError("RoboCasa365 codec is unavailable before reset")
        unknown_arms = set(action.arms) - set(self.arms)
        if unknown_arms:
            return StepResult(
                ok=False,
                error=ApiError(
                    ErrorCode.NOT_FOUND,
                    f"unknown RoboCasa365 arms: {sorted(unknown_arms)}",
                ),
            )
        cmd = action.arms.get("primary")
        if cmd is not None and cmd.target.shape != self.get_robot_state().joint_positions["primary"].shape:
            return StepResult(
                ok=False,
                error=ApiError(
                    ErrorCode.INVALID_REQUEST,
                    "command dimension does not match arm 'primary'",
                ),
            )
        if self._run_observer is not None:
            self._run_observer.before_step(action)
        if cmd is not None:
            self._joint_targets["primary"] = np.array(cmd.target, copy=True)
            if cmd.gripper_position is not None:
                self._gripper_targets["primary"] = cmd.gripper_position
        try:
            native = self._codec.encode(
                action,
                self.get_robot_state(),
                joint_targets=self._joint_targets,
                gripper_targets=self._gripper_targets,
                base_velocity=base_velocity,
                base_mode=base_mode,
                torso_delta=torso_delta,
            )
            raw, reward, done, info = env.step(native)
            self._elapsed_steps += 1
            self._raw_observation = raw
            self._last_reward = float(reward)
            self._last_terminated = bool(done and self.check_success())
            self._last_truncated = bool(done and not self._last_terminated)
            # Evaluator-side latching of the first step that satisfied the
            # official predicate. Never early-terminates and never reaches the
            # running program: it only feeds the scorer, so a program that
            # succeeds and then disturbs the scene stays distinguishable from
            # one that never reached the goal state.
            if self._success_observed_step is None and callable(
                getattr(env, "_check_success", None)
            ):
                if bool(env._check_success()):
                    self._success_observed_step = self._elapsed_steps
            result = StepResult(
                ok=True,
                observation=self.get_observation(),
                terminated=self._last_terminated,
                truncated=self._last_truncated,
                error=None,
                diagnostics={
                    "control_period_s": self.control_period_s,
                    "step_index": self._elapsed_steps,
                    "native_info": info,
                },
            )
        except Exception as exc:
            result = StepResult(
                ok=False,
                error=ApiError(
                    ErrorCode.ADAPTER_FAILED,
                    f"RoboCasa365 native step failed: {exc}",
                    details={"exception_type": type(exc).__name__},
                ),
            )
        if self._protocol_evaluator is not None:
            self._protocol_evaluator.after_step(action, result)
        if self._run_observer is not None:
            self._run_observer.after_step(action, result)
        return StepResult(
            ok=result.ok,
            observation=result.observation,
            terminated=result.terminated,
            truncated=result.truncated,
            error=result.public_view().error if result.error is not None else None,
            diagnostics={
                "control_period_s": self.control_period_s,
                "step_index": self._elapsed_steps,
            },
        )

    def step(self, action: RobotAction) -> StepResult:
        return self._step_native(action)

    def execute_trajectory(
        self, trajectory: Trajectory | SynchronizedTrajectory
    ) -> ExecutionResult:
        if not isinstance(trajectory, Trajectory | SynchronizedTrajectory):
            raise ValueError("trajectory must be a Trajectory or SynchronizedTrajectory")
        if trajectory.embodiment != self.embodiment:
            raise ValueError(
                f"trajectory embodiment {trajectory.embodiment!r} does not match {self.embodiment!r}"
            )
        if not np.isclose(trajectory.dt_s, self.control_period_s, atol=1e-9, rtol=0.0):
            raise ValueError("trajectory dt_s must equal the RoboCasa365 control period")
        state = self.get_robot_state()
        if isinstance(trajectory, Trajectory):
            positions = {trajectory.arm: trajectory.joint_positions}
            names = {trajectory.arm: trajectory.joint_names}
            grippers = (
                None
                if trajectory.gripper_positions is None
                else {trajectory.arm: trajectory.gripper_positions}
            )
            count = len(trajectory.joint_positions)
        else:
            positions = trajectory.joint_positions
            names = trajectory.joint_names
            grippers = trajectory.gripper_positions
            count = trajectory.waypoint_count
        if not set(positions).issubset(self.arms):
            raise ValueError("trajectory contains an unavailable arm")
        stale = self._stale_trajectory_result(trajectory, state)
        if stale is not None:
            return stale
        for arm, trajectory_names in names.items():
            if tuple(trajectory_names) != tuple(state.joint_names[arm]):
                raise ValueError(f"trajectory joint_names do not match arm {arm!r}")
        indices, stride = self._trajectory_waypoint_indices(positions, count)
        # Fail fast when the plan cannot fit in the remaining episode budget:
        # executing it would burn the rest of the horizon and end truncated
        # anyway (observed: one 284-tick move that could never complete).
        remaining = max(0, int(self.horizon) - int(self._elapsed_steps))
        if len(indices) > remaining:
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(
                    ErrorCode.INVALID_REQUEST,
                    "trajectory cannot fit in the remaining episode budget",
                    details={"waypoints": len(indices), "remaining": remaining},
                ),
                diagnostics={"waypoints": len(indices), "remaining": remaining},
            )
        final: Observation | None = None
        steps = 0

        def commands(waypoint: int) -> dict[str, ArmCommand]:
            return {
                arm: ArmCommand(
                    mode="joint_position",
                    target=values[waypoint],
                    gripper_position=(None if grippers is None else float(grippers[arm][waypoint])),
                    embodiment=self.embodiment,
                )
                for arm, values in positions.items()
            }

        for waypoint in indices:
            result = self.step(RobotAction(commands(waypoint)))
            if not result.ok or result.observation is None:
                return ExecutionResult(
                    ok=False,
                    steps_executed=steps,
                    final_observation=final,
                    error=result.error,
                )
            steps += 1
            final = result.observation
            if result.terminated or result.truncated:
                errors = {
                    arm: float(np.max(np.abs(final.robot_state.joint_positions[arm] - values[-1])))
                    for arm, values in positions.items()
                }
                return ExecutionResult(
                    ok=False,
                    steps_executed=steps,
                    final_observation=final,
                    terminated=result.terminated,
                    truncated=result.truncated,
                    error=self._terminal_error(result.terminated, result.truncated),
                    final_errors=errors,
                    diagnostics={"joint_error_rad": errors},
                )

        errors = {
            arm: float(np.max(np.abs(final.robot_state.joint_positions[arm] - values[-1])))
            for arm, values in positions.items()
        }
        remaining_after_trajectory = max(0, int(self.horizon) - int(self._elapsed_steps))
        # A move that has not converged after twice its executed waypoint count
        # is a failed move, not a slow one: stop before it eats the episode
        # (the old minimum-120 settle burned 160-260 ticks per failed move).
        monitor = TrajectorySettleMonitor(
            max(errors.values()),
            base_steps=min(TRAJECTORY_SETTLE_BASE_STEPS, max(1, remaining_after_trajectory)),
            max_steps=min(
                TRAJECTORY_MAX_SETTLE_STEPS,
                TRAJECTORY_SETTLE_MAX_STEPS,
                max(1, remaining_after_trajectory),
            ),
        )
        while not monitor.should_stop_for_stall():
            if max(errors.values()) <= TRAJECTORY_TOLERANCE_RAD:
                break
            # Never settle past the episode end: that is exactly the "burn the
            # remaining horizon on a move that cannot finish" failure mode.
            if self._elapsed_steps >= self.horizon:
                return ExecutionResult(
                    ok=False,
                    steps_executed=steps,
                    final_observation=final,
                    error=ApiError(
                        ErrorCode.TIMEOUT,
                        "trajectory settle stopped at the episode horizon",
                        details={"joint_error_rad": errors},
                    ),
                    final_errors=errors,
                    diagnostics={"joint_error_rad": errors},
                )
            result = self.step(RobotAction(commands(count - 1)))
            if not result.ok or result.observation is None:
                return ExecutionResult(
                    ok=False,
                    steps_executed=steps,
                    final_observation=final,
                    error=result.error,
                )
            steps += 1
            final = result.observation
            errors = {
                arm: float(np.max(np.abs(final.robot_state.joint_positions[arm] - values[-1])))
                for arm, values in positions.items()
            }
            if result.terminated or result.truncated:
                return ExecutionResult(
                    ok=False,
                    steps_executed=steps,
                    final_observation=final,
                    terminated=result.terminated,
                    truncated=result.truncated,
                    error=self._terminal_error(result.terminated, result.truncated),
                    final_errors=errors,
                    diagnostics={"joint_error_rad": errors},
                )
            monitor.record_step(max(errors.values()))
        if max(errors.values()) > TRAJECTORY_TOLERANCE_RAD:
            return ExecutionResult(
                ok=False,
                steps_executed=steps,
                final_observation=final,
                error=ApiError(
                    ErrorCode.TIMEOUT,
                    "final trajectory waypoint did not converge",
                    details={"joint_error_rad": errors},
                ),
                final_errors=errors,
            )
        return ExecutionResult(
            ok=True,
            steps_executed=steps,
            final_observation=final,
            final_errors=errors if final is not None else {},
            diagnostics={
                "joint_error_rad": errors if final is not None else {},
                "waypoint_stride": stride,
                "waypoints_executed": len(indices),
            },
        )

    def set_grippers(self, positions: Mapping[str, float]) -> ExecutionResult:
        if not isinstance(positions, Mapping) or set(positions) != set(self.arms):
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(ErrorCode.INVALID_REQUEST, "positions must name every RoboCasa365 arm"),
            )
        try:
            numeric = float(positions["primary"])
        except (TypeError, ValueError):
            numeric = float("nan")
        if not np.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(
                    ErrorCode.INVALID_REQUEST,
                    "gripper position for 'primary' must be finite and in [0, 1]",
                ),
            )
        state = self.get_robot_state()
        result = self.step(
            RobotAction(
                arms={
                    "primary": ArmCommand(
                        "joint_position",
                        self._joint_targets.get("primary", state.joint_positions["primary"]),
                        numeric,
                        embodiment=self.embodiment,
                    )
                }
            )
        )
        terminal = result.terminated or result.truncated
        return ExecutionResult(
            ok=result.ok and not terminal,
            steps_executed=1 if result.ok else 0,
            final_observation=result.observation,
            terminated=result.terminated,
            truncated=result.truncated,
            error=result.error
            or (self._terminal_error(result.terminated, result.truncated) if terminal else None),
        )

    def set_gripper(self, position: float, *, arm: str = "primary") -> ExecutionResult:
        if arm not in self.arms:
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(ErrorCode.NOT_FOUND, f"unknown arm {arm!r}"),
            )
        numeric = float(position)
        if not np.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(ErrorCode.INVALID_REQUEST, "gripper position must be in [0, 1]"),
            )
        self._gripper_targets[arm] = numeric
        result: StepResult | None = None
        final: Observation | None = None
        step_index = 0
        previous = None
        stable = 0
        start_measured = None
        for step_index in range(30):
            result = self.step(
                RobotAction(
                    {
                        arm: ArmCommand(
                            "joint_position",
                            self._joint_targets.get(
                                arm, self.get_robot_state().joint_positions[arm]
                            ),
                            numeric,
                            embodiment=self.embodiment,
                        )
                    }
                )
            )
            if not result.ok or result.observation is None:
                break
            final = result.observation
            if result.terminated or result.truncated:
                break
            # Early stop: the jaw reached the target, or it stalled at a contact
            # width (closing on an object) for two consecutive ticks. The old
            # fixed 30-tick wait burned ~90 ticks per episode on open/close calls.
            measured = self._measured_gripper(0)
            if start_measured is None:
                start_measured = measured
            if abs(measured - numeric) <= 0.02:
                break
            # A stall only counts once the jaw has travelled AND is past the
            # half-way zone: the closing sweep starts slowly near the open
            # value, and stopping there buried the jaws at ~0.89 (a wide-open
            # empty grasp) in the gate runs. A true contact stall happens in
            # the middle of the travel, where the jaw meets the object.
            moved = abs(measured - start_measured)
            in_stall_zone = abs(measured - numeric) <= 0.60
            if (
                moved >= 0.10
                and in_stall_zone
                and previous is not None
                and abs(measured - previous) <= 0.0005
            ):
                stable += 1
                if stable >= 4:
                    break
            else:
                stable = 0
            previous = measured
        assert result is not None
        terminal = result.terminated or result.truncated
        return ExecutionResult(
            ok=result.ok and not terminal,
            steps_executed=step_index + 1 if result.ok else step_index,
            final_observation=final,
            terminated=result.terminated,
            truncated=result.truncated,
            error=result.error
            or (self._terminal_error(result.terminated, result.truncated) if terminal else None),
        )

    # ------------------------------------------------------------------ extensions (public)
    def get_base_pose(self) -> tuple[float, float, float]:
        """Return planar ``(x, y, yaw)`` of the Omron base relative to episode start (``odom``)."""
        sim = self._require_env().sim
        try:
            world_from_base = self._body_transform(sim, self.MOBILE_BASE_BODY)
        except Exception:
            world_from_base = self._body_transform(sim, self.BASE_FRAME)
        odom_from_base = self._odom_from_world @ world_from_base
        return _planar_pose_of(odom_from_base)

    def navigate_to_pose(
        self,
        x: float,
        y: float,
        yaw: float = 0.0,
        *,
        tolerance_m: float = 0.04,
        tolerance_rad: float = 0.08,
        max_steps: int = 400,
    ) -> ExecutionResult:
        """Drive the Omron mobile base in closed loop to ``(x, y, yaw)`` in ``odom``."""
        goal = np.array([x, y, yaw], dtype=np.float64)
        if not np.all(np.isfinite(goal)) or max_steps <= 0 or tolerance_m <= 0.0 or tolerance_rad <= 0.0:
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(
                    ErrorCode.INVALID_REQUEST,
                    "navigation goal must be finite and tolerances/max_steps positive",
                ),
            )
        final: Observation | None = None
        steps = 0
        hold_joints = np.array(
            self._joint_targets.get("primary", self.get_robot_state().joint_positions["primary"]),
            copy=True,
        )
        hold_gripper = self._gripper_targets.get("primary", self._measured_gripper(0))
        for _ in range(int(max_steps)):
            cx, cy, cyaw = self.get_base_pose()
            dx_odom = float(goal[0]) - cx
            dy_odom = float(goal[1]) - cy
            dyaw = _wrap_angle(float(goal[2]) - cyaw)
            dist = math.hypot(dx_odom, dy_odom)
            if dist <= tolerance_m and abs(dyaw) <= tolerance_rad:
                # One zero-velocity settle tick.
                hold = RobotAction(
                    {
                        "primary": ArmCommand(
                            "joint_position", hold_joints, hold_gripper, embodiment=self.embodiment
                        )
                    }
                )
                self._step_native(hold, base_velocity=(0.0, 0.0, 0.0), base_mode=1.0)
                return ExecutionResult(
                    ok=True,
                    steps_executed=steps,
                    final_observation=final or self.get_observation(),
                    final_errors={"position_m": dist, "yaw_rad": abs(dyaw)},
                )
            # Body frame x points along robot forward heading at angle cyaw in odom.
            cos_y, sin_y = math.cos(cyaw), math.sin(cyaw)
            dx_body = cos_y * dx_odom + sin_y * dy_odom
            dy_body = -sin_y * dx_odom + cos_y * dy_odom
            vx = float(np.clip(5.0 * dx_body, -1.0, 1.0))
            vy = float(np.clip(5.0 * dy_body, -1.0, 1.0))
            vyaw = float(np.clip(4.0 * dyaw, -1.0, 1.0))
            hold = RobotAction(
                {
                    "primary": ArmCommand(
                        "joint_position", hold_joints, hold_gripper, embodiment=self.embodiment
                    )
                }
            )
            step_res = self._step_native(hold, base_velocity=(vx, vy, vyaw), base_mode=1.0)
            if not step_res.ok or step_res.observation is None:
                return ExecutionResult(
                    ok=False,
                    steps_executed=steps,
                    final_observation=final,
                    error=step_res.error,
                )
            steps += 1
            final = step_res.observation
            if step_res.terminated or step_res.truncated:
                return ExecutionResult(
                    ok=False,
                    steps_executed=steps,
                    final_observation=final,
                    terminated=step_res.terminated,
                    truncated=step_res.truncated,
                    error=self._terminal_error(step_res.terminated, step_res.truncated),
                )
        cx, cy, cyaw = self.get_base_pose()
        errors = {
            "position_m": math.hypot(float(goal[0]) - cx, float(goal[1]) - cy),
            "yaw_rad": abs(_wrap_angle(float(goal[2]) - cyaw)),
        }
        if errors["position_m"] <= tolerance_m and errors["yaw_rad"] <= tolerance_rad:
            return ExecutionResult(
                ok=True, steps_executed=steps, final_observation=final, final_errors=errors
            )
        return ExecutionResult(
            ok=False,
            steps_executed=steps,
            final_observation=final,
            error=ApiError(
                ErrorCode.TIMEOUT,
                "mobile base did not reach navigation goal within max_steps",
                details=errors,
            ),
            final_errors=errors,
        )

    def _resolve_torso(self) -> None:
        """Locate the Omron base's lifting column joint (``joint_torso_height``).

        Not every PandaOmron model variant carries the column; resolution is a
        scan, so ``move_torso`` reports UNSUPPORTED instead of failing reset.
        """
        sim = self._require_env().sim
        self._torso_qpos_addr = None
        self._torso_range = None
        self._torso_home = None
        for name in sim.model.joint_names:
            if not name.endswith("torso_height"):
                continue
            joint_id = int(sim.model.joint_name2id(name))
            self._torso_qpos_addr = int(sim.model.jnt_qposadr[joint_id])
            self._torso_range = (
                float(sim.model.jnt_range[joint_id][0]),
                float(sim.model.jnt_range[joint_id][1]),
            )
            self._torso_home = float(sim.data.qpos[self._torso_qpos_addr])
            return

    def _torso_height(self) -> float:
        if self._torso_qpos_addr is None:
            raise RuntimeError("this PandaOmron model has no torso height joint")
        return float(self._require_env().sim.data.qpos[self._torso_qpos_addr])

    def move_torso(
        self,
        height_m: float,
        *,
        tolerance_m: float = 0.005,
        max_steps: int = 200,
    ) -> ExecutionResult:
        """Servo the lifting column to ``height_m`` (meters, within joint range).

        Closed loop on the measured joint: the torso action slot is an
        incremental JOINT_POSITION delta (+/- ``TORSO_MAX_STEP_M`` per tick),
        so each tick commands the clipped distance-to-goal and the arm holds.
        """
        if self._torso_qpos_addr is None:
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(
                    ErrorCode.UNSUPPORTED, "this PandaOmron model has no torso height joint"
                ),
            )
        target = float(height_m)
        low, high = self._torso_range or (0.0, 0.0)
        if (
            not np.isfinite(target)
            or not low - 1e-9 <= target <= high + 1e-9
            or tolerance_m <= 0.0
            or max_steps <= 0
        ):
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(
                    ErrorCode.INVALID_REQUEST,
                    f"torso height must be finite in [{low}, {high}] and tolerances/max_steps positive",
                ),
            )
        final: Observation | None = None
        steps = 0
        hold_joints = np.array(
            self._joint_targets.get("primary", self.get_robot_state().joint_positions["primary"]),
            copy=True,
        )
        hold_gripper = self._gripper_targets.get("primary", self._measured_gripper(0))
        for _ in range(int(max_steps)):
            error_m = target - self._torso_height()
            if abs(error_m) <= tolerance_m:
                hold = RobotAction(
                    {
                        "primary": ArmCommand(
                            "joint_position", hold_joints, hold_gripper, embodiment=self.embodiment
                        )
                    }
                )
                self._step_native(hold, base_velocity=(0.0, 0.0, 0.0), base_mode=-1.0)
                return ExecutionResult(
                    ok=True,
                    steps_executed=steps,
                    final_observation=final or self.get_observation(),
                    final_errors={"height_m": abs(error_m)},
                )
            command = float(np.clip(error_m / TORSO_MAX_STEP_M, -1.0, 1.0))
            hold = RobotAction(
                {
                    "primary": ArmCommand(
                        "joint_position", hold_joints, hold_gripper, embodiment=self.embodiment
                    )
                }
            )
            step_res = self._step_native(
                hold, base_velocity=(0.0, 0.0, 0.0), base_mode=-1.0, torso_delta=command
            )
            if not step_res.ok or step_res.observation is None:
                return ExecutionResult(
                    ok=False, steps_executed=steps, final_observation=final, error=step_res.error
                )
            steps += 1
            final = step_res.observation
            if step_res.terminated or step_res.truncated:
                return ExecutionResult(
                    ok=False,
                    steps_executed=steps,
                    final_observation=final,
                    terminated=step_res.terminated,
                    truncated=step_res.truncated,
                    error=self._terminal_error(step_res.terminated, step_res.truncated),
                )
        error_m = abs(target - self._torso_height())
        errors = {"height_m": error_m}
        if error_m <= tolerance_m:
            return ExecutionResult(
                ok=True, steps_executed=steps, final_observation=final, final_errors=errors
            )
        return ExecutionResult(
            ok=False,
            steps_executed=steps,
            final_observation=final,
            error=ApiError(
                ErrorCode.TIMEOUT, "torso did not reach the target height within max_steps",
                details=errors,
            ),
            final_errors=errors,
        )

    def reset_torso(self) -> ExecutionResult:
        """Return the lifting column to the height it had at episode start."""
        if self._torso_home is None:
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(
                    ErrorCode.UNSUPPORTED, "this PandaOmron model has no torso height joint"
                ),
            )
        return self.move_torso(self._torso_home)

    @staticmethod
    def _trajectory_waypoint_indices(
        positions: Mapping[str, np.ndarray], count: int
    ) -> tuple[list[int], int]:
        '''Subsample a planned trajectory for execution.

        The planner emits one waypoint per control period; executing every one
        makes long transits cost 140-200 ticks. Skipping intermediate waypoints
        (bounded so no joint moves more than TRAJECTORY_MAX_JOINT_STEP_RAD per
        executed tick) keeps the planned path and the exact final waypoint while
        cutting the tick count 2-6x. A stride of 1 means the plan already runs at
        the per-tick joint limit.
        '''
        if count <= 1:
            return list(range(count)), 1
        arrays = [
            np.asarray(values, dtype=np.float64)
            for values in positions.values()
            if np.asarray(values, dtype=np.float64).ndim == 2
        ]
        if not arrays:
            return list(range(count)), 1
        # Controlled 2x: execute every second waypoint when that keeps each
        # executed step within the per-tick joint limit. Aggressive greedy
        # striding destabilized tracking (pre-grasp transits timed out and the
        # jaws closed at ~0.92); 2x matches the requested 140-200 -> 80-100
        # compression while staying close to the planned motion.
        max_step_delta = max(
            (
                float(np.max(np.abs(np.diff(array, axis=0))))
                for array in arrays
                if array.shape[0] > 1
            ),
            default=0.0,
        )
        # Only long transits are strided: short moves (descend / align / place)
        # run 1:1 so the fine approach geometry the program depends on is
        # unchanged. This keeps the speedup where the ticks are.
        stride = (
            2
            if count >= TRAJECTORY_STRIDE_MIN_WAYPOINTS
            and max_step_delta * 2.0 <= TRAJECTORY_MAX_JOINT_STEP_RAD
            else 1
        )
        indices = list(range(0, count, stride))
        # Track the last few waypoints one by one: near the final pose the arm
        # must arrive precisely.
        tail_start = max(0, count - TRAJECTORY_FINE_TAIL_WAYPOINTS)
        indices = sorted(set([i for i in indices if i < tail_start] + list(range(tail_start, count))))
        if indices[-1] != count - 1:
            indices.append(count - 1)
        return indices, stride

    @staticmethod
    def _terminal_error(terminated: bool, truncated: bool) -> ApiError:
        if truncated:
            return ApiError(
                ErrorCode.TRUNCATED,
                "episode was truncated before trajectory execution completed",
            )
        return ApiError(
            ErrorCode.TERMINATED,
            "episode terminated before trajectory execution completed",
        )

    @staticmethod
    def _stale_trajectory_result(
        trajectory: Trajectory | SynchronizedTrajectory,
        state: RobotState,
    ) -> ExecutionResult | None:
        expected = trajectory.expected_start
        if set(expected.arms) != set(state.arms):
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(ErrorCode.STALE_PLAN, "trajectory arm set is stale"),
            )
        joint_errors: dict[str, float] = {}
        gripper_errors: dict[str, float] = {}
        for arm in state.arms:
            if tuple(expected.joint_names[arm]) != tuple(state.joint_names[arm]):
                return ExecutionResult(
                    ok=False,
                    steps_executed=0,
                    error=ApiError(
                        ErrorCode.STALE_PLAN,
                        f"trajectory joint names are stale for arm {arm!r}",
                    ),
                )
            joint_errors[arm] = float(
                np.max(np.abs(expected.joint_positions[arm] - state.joint_positions[arm]))
            )
            gripper_errors[arm] = abs(
                expected.gripper_positions[arm] - state.gripper_positions[arm]
            )
        if (
            max(joint_errors.values()) <= TRAJECTORY_START_TOLERANCE_RAD
            and max(gripper_errors.values()) <= TRAJECTORY_START_TOLERANCE_RAD
        ):
            return None
        return ExecutionResult(
            ok=False,
            steps_executed=0,
            error=ApiError(
                ErrorCode.STALE_PLAN,
                "trajectory start no longer matches measured robot state",
                details={
                    "joint_error_rad": joint_errors,
                    "gripper_error": gripper_errors,
                    "tolerance": TRAJECTORY_START_TOLERANCE_RAD,
                },
            ),
            final_errors=joint_errors,
        )

    def ik_request(self, target_pose: Pose, state: RobotState, arm: str) -> tuple[Pose, RobotState]:
        """Convert grip-site Pose in ``robot0_base`` (Panda arm pedestal) to ``panda_hand`` Pose."""
        if arm != "primary" or arm not in state.joint_positions:
            raise ValueError(f"unknown arm {arm!r}")
        hand_target = target_pose.as_matrix().copy()
        hand_target[:3, :3] = hand_target[:3, :3] @ _EEF_TO_HAND_ROTATION
        return matrix_to_pose(hand_target, frame=self.BASE_FRAME), state

    def check_success(self) -> bool:
        checker = getattr(self._require_env(), "_check_success", None)
        if not callable(checker):
            raise RuntimeError("RoboCasa365 environment has no success predicate")
        return bool(checker())

    def compute_reward(self) -> float | None:
        return self._last_reward

    def get_task_metadata(self) -> Mapping[str, object]:
        return MappingProxyType(self.metadata.to_manifest_record())

    def get_controller_metadata(self) -> Mapping[str, object]:
        low, high = self.action_bounds
        return MappingProxyType(
            {
                "action_dimension": int(low.size),
                "action_lower_bounds": tuple(float(value) for value in low),
                "action_upper_bounds": tuple(float(value) for value in high),
                "arm_names": self.arms,
                "base_frame": self.BASE_FRAME,
                "camera_names": self.metadata.camera_names,
                "control_frequency_hz": self.control_frequency,
                "control_period_s": self.control_period_s,
                "controller": self.controller,
                "gripper_semantics": {
                    "normalized": "0=closed, 1=open",
                    "native": "1=closed, -1=open",
                },
                "mobile_base": True,
                "torso": (
                    {
                        "height_range_m": [self._torso_range[0], self._torso_range[1]],
                        "home_height_m": self._torso_home,
                        "max_step_m": TORSO_MAX_STEP_M,
                        "semantics": "move_torso(height_m) servos the lifting column closed-loop",
                    }
                    if self._torso_range is not None
                    else None
                ),
                "supported_action_modes": ("joint_position", "navigate_to_pose"),
            }
        )

    def _close_environment(self) -> None:
        if self._env is not None:
            close = getattr(self._env, "close", None)
            if callable(close):
                close()
        self._env = None

    def close(self) -> None:
        if self._closed:
            return
        self._close_environment()
        self._closed = True


BASE_FRAME = RoboCasa365Adapter.BASE_FRAME

__all__ = ["BASE_FRAME", "RoboCasa365Adapter"]
