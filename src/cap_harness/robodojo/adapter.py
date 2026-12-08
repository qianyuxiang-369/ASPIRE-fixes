"""Typed, frame-explicit adapter for RoboDojo Isaac Sim manipulation tasks."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
import copy
import importlib
import os
from pathlib import Path
import sys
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
)
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.geometry import matrix_to_pose
from cap_harness.robodojo.codec import (
    ARMS_TO_ROBODOJO,
    DEFAULT_ARMS,
    ROBODOJO_TO_ARMS,
    X5_JOINT_DIMENSION,
    RoboDojoActionCodec,
)
from cap_harness.robodojo.registry import (
    REPO_ROOT,
    RoboDojoTaskMetadata,
    RoboDojoTaskRegistry,
)

X5_JOINT_NAMES = tuple(f"joint{index}" for index in range(1, X5_JOINT_DIMENSION + 1))
CAMERA_NAMES = ("cam_head", "cam_left_wrist", "cam_right_wrist")
DEFAULT_CONFIG_NAME = "arx_x5"
DEFAULT_CONTROL_FREQUENCY = 25.0  # obs collect_freq: one action spans 10 sim steps of dt=0.004
DEFAULT_CAMERA_WIDTH = 640
DEFAULT_CAMERA_HEIGHT = 480
CAMERA_TYPE_TABLES = ("GEMINI_345LG", "THIRD_VIEW", "D435", "LARGE_D435")
SUCCESS_REWARD_THRESHOLD = 1.0 - 1e-3
TRAJECTORY_TOLERANCE_RAD = 0.01
TRAJECTORY_START_TOLERANCE_RAD = 0.02
TRAJECTORY_MAX_STEPS_PER_WAYPOINT = 120
GRIPPER_SETTLE_STEPS = 30
GRIPPER_TOLERANCE = 0.05

# Isaac Sim cameras use the USD/OpenGL axis convention (-Z forward, +Y up).
# cap_harness camera frames are +Z forward, +Y down; this right factor converts
# the camera-to-world rotation, mirroring the RoboCasa365 adapter.
_IMAGE_FROM_OPENGL = np.diag((1.0, -1.0, -1.0, 1.0))

_SIMULATION_APP: Any = None


def _prepare_process_environment(repo_root: Path) -> None:
    """Make RoboDojo importable and silence the Isaac Sim EULA prompt.

    Must run before any ``isaacsim``/``isaaclab`` import: the EULA flag is read
    while the Kit kernel bootstraps, and an unset flag blocks on stdin in
    headless processes.
    """
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    repo_root = str(repo_root)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def _ensure_simulation_app(repo_root: Path) -> Any:
    """Launch (once per process) the headless Omniverse Kit application."""
    global _SIMULATION_APP
    if _SIMULATION_APP is not None:
        return _SIMULATION_APP
    _prepare_process_environment(repo_root)
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args([])
    args.headless = True
    args.enable_cameras = True
    # Mirrors src/eval_client/main.py: headless evaluations keep the video path
    # active so the capture managers render on demand.
    args.video = True
    # Camera frames must not lag physics: make each Kit update wait for its frame.
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    add_zero_delay_kit_args(args)
    app_launcher = AppLauncher(args)
    _SIMULATION_APP = app_launcher.app
    return _SIMULATION_APP


def close_simulation_app() -> None:
    """Tear down the process-wide Kit application (adapters only borrow it)."""
    global _SIMULATION_APP
    if _SIMULATION_APP is not None:
        _SIMULATION_APP.close()
        _SIMULATION_APP = None


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


class RoboDojoAdapter:
    """Normalize RoboDojo (dual x5) without exposing native simulator state.

    ``BASE_FRAME`` is env 0's origin frame: the frame in which both x5 arms
    are placed by their ``default_root_pos`` and in which RoboDojo reports
    end-effector poses (``RobotManager.get_real_endpose(is_relative=True)``).
    cap_harness ``primary`` is RoboDojo's ``left_arm`` and ``secondary`` is
    ``right_arm``.

    ``reset(seed=...)``: the seed selects the official ``Eval_Layout`` episode
    for the task (index into ``Assets/Eval_Layout/RoboDojo/<config>/<eval_seed>``),
    exactly as SeedManager does upstream; it also seeds the simulation RNG.
    Valid range: ``0 <= seed < num_layouts``.
    """

    gripper_holds_intermediate = False

    BASE_FRAME = "robodojo_base"

    def __init__(
        self,
        *,
        registry: RoboDojoTaskRegistry | None = None,
        env_factory: Callable[..., Any] | None = None,
        repo_root: Path = REPO_ROOT,
        config_name: str = DEFAULT_CONFIG_NAME,
        eval_seed: int = 0,
        control_frequency: float = DEFAULT_CONTROL_FREQUENCY,
        camera_width: int = DEFAULT_CAMERA_WIDTH,
        camera_height: int = DEFAULT_CAMERA_HEIGHT,
        horizon: int | None = None,
        save_dir: str | Path | None = None,
        run_observer: Any | None = None,
    ) -> None:
        _prepare_process_environment(Path(repo_root))
        self.repo_root = Path(repo_root)
        self.registry = registry or RoboDojoTaskRegistry(repo_root=self.repo_root)
        self._env_factory = env_factory
        self.config_name = str(config_name)
        self.eval_seed = int(eval_seed)
        self.control_frequency = float(control_frequency)
        if not np.isfinite(self.control_frequency) or self.control_frequency <= 0:
            raise ValueError("control_frequency must be positive and finite")
        if camera_width <= 0 or camera_height <= 0:
            raise ValueError("camera dimensions must be positive")
        if horizon is not None and horizon <= 0:
            raise ValueError("horizon must be positive when supplied")
        self.control_period_s = 1.0 / self.control_frequency
        # run_program passes these directly; they override the RoboDojo camera
        # type tables and truncate the task's step limit when set.
        self.camera_width = int(camera_width)
        self.camera_height = int(camera_height)
        self.horizon = None if horizon is None else int(horizon)
        self.save_dir = None if save_dir is None else Path(save_dir)
        self._run_observer = run_observer
        self._env: Any = None
        self._env_config: Any = None
        self._metadata: RoboDojoTaskMetadata | None = None
        self._task_context: TaskContext | None = None
        self._codec: RoboDojoActionCodec | None = None
        self._gripper_targets: dict[str, float] = {}
        self._joint_targets: dict[str, np.ndarray] = {}
        self._elapsed_steps = 0
        self._seed: int | None = None
        self._success_observed_step: int | None = None
        self._last_reward: float | None = None
        self._last_terminated = False
        self._last_truncated = False
        self._step_limit: int | None = None
        self._planner: Any | None = None
        self._closed = False

    # ------------------------------------------------------------------ basics
    @property
    def embodiment(self) -> str:
        return "robodojo"

    @property
    def arms(self) -> tuple[str, ...]:
        return DEFAULT_ARMS

    @property
    def current_time_s(self) -> float:
        return self._elapsed_steps * self.control_period_s

    @property
    def metadata(self) -> RoboDojoTaskMetadata:
        if self._metadata is None:
            raise RuntimeError("reset() must be called before task metadata is available")
        return self._metadata

    @property
    def num_layouts(self) -> int:
        """Number of official Eval_Layout episodes for the active task."""
        return len(self._require_env().seed_manager.seed_info)

    @property
    def step_limit(self) -> int | None:
        """Per-episode action limit (task ``step_lim``), if the task defines one."""
        return self._step_limit

    @property
    def success_observed_step(self) -> int | None:
        """First control tick whose state satisfied the official predicate."""
        return self._success_observed_step

    @property
    def native_env(self) -> Any:
        """Runtime-only native environment; never registered with generated code."""
        return self._require_env()

    def planner(self) -> Any:
        """In-process cuRobo v2 planner bound to this adapter's environment."""
        if self._planner is None:
            from cap_harness.robodojo.planning import RoboDojoPlanner

            self._planner = RoboDojoPlanner(self)
        return self._planner

    def _require_env(self) -> Any:
        if self._env is None:
            raise RuntimeError("reset() must be called before using the RoboDojo adapter")
        return self._env

    # ------------------------------------------------------------- config/env
    def _build_env_config(self, metadata: RoboDojoTaskMetadata) -> Any:
        """Assemble sim/scene/camera/robot/task_env configs as main.py does."""
        from omegaconf import OmegaConf

        env_config_dir = self.repo_root / "env_cfg"
        eval_cfg = _load_yaml(env_config_dir / f"{self.config_name}.yml")
        if not isinstance(eval_cfg.get("config"), dict):
            raise RuntimeError(f"{self.config_name}.yml has no config section")
        sim_cfg = _load_yaml(env_config_dir / "sim" / f"{eval_cfg['config']['sim']}.yml")
        scene_cfg = _load_yaml(env_config_dir / "scene" / f"{eval_cfg['config']['scene']}.yml")
        camera_cfg = _load_yaml(env_config_dir / "camera" / f"{eval_cfg['config']['camera']}.yml")
        robot_cfg = _load_yaml(env_config_dir / "robot" / f"{eval_cfg['config']['robot']}.yml")
        task_cfg = _load_yaml(
            self.repo_root / "task" / "RoboDojo" / "config" / f"{metadata.task_name}.yml"
        )

        eval_cfg["task_name"] = metadata.task_name
        eval_cfg["config_name"] = self.config_name
        eval_cfg["num_envs"] = 1
        eval_cfg["seed"] = self.eval_seed
        eval_cfg.setdefault("observation", {})
        # Force the calibrated observation channels the harness needs; the shipped
        # arx_x5.yml ships them disabled (rgb only).
        vision_cfg = dict(eval_cfg["observation"].get("vision") or {})
        vision_cfg["depth"] = True
        vision_cfg["approximate_depth"] = False
        vision_cfg["intrinsic_matrix"] = True
        vision_cfg["extrinsic_matrix"] = True
        eval_cfg["observation"]["vision"] = vision_cfg
        # The camera configs comment out distance_to_image_plane_capture; the
        # metric-depth annotator must exist for ObsManager to expose depth.
        annotators = camera_cfg.setdefault("annotator", {})
        for camera_name in CAMERA_NAMES:
            camera_annotators = annotators.setdefault(camera_name, {})
            camera_annotators["distance_to_image_plane_capture"] = {
                "type": "distance_to_image_plane",
                "device": "cpu",
            }

        env_cfg = OmegaConf.create(
            {
                "sim": sim_cfg,
                "scene": scene_cfg,
                "camera": camera_cfg,
                "robot": robot_cfg,
                "task_env": task_cfg,
                "eval_cfg": eval_cfg,
            }
        )
        # Single-env adapter: the shipped sim_config.yml defaults to 10 envs.
        OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
        OmegaConf.update(env_cfg, "eval_cfg.num_envs", 1, force_add=True)
        from utils.pipeline_utils import process_config, process_randomization

        env_cfg = process_randomization(env_cfg)
        env_cfg, _eval_num = process_config(env_cfg, task_name=metadata.task_name)
        # process_config may swap the whole camera config for a task that overrides
        # camera_config; re-force the metric-depth annotators on the final config.
        for camera_name in CAMERA_NAMES:
            OmegaConf.update(
                env_cfg,
                f"camera.annotator.{camera_name}.distance_to_image_plane_capture",
                {"type": "distance_to_image_plane", "device": "cpu"},
                force_add=True,
            )
        OmegaConf.update(
            env_cfg,
            "camera.default_frequency",
            eval_cfg["observation"].get("collect_freq", 0),
            force_add=True,
        )
        return env_cfg

    def _default_env_factory(
        self, metadata: RoboDojoTaskMetadata, seed: int, env_cfg: Any, app: Any
    ) -> Any:
        """Build the bare TaskEnv plus the eval-side managers EvalEnv would add."""
        from copy import deepcopy
        import tempfile

        # Camera resolution lives in the camera-type tables, not in camera_config
        # yml, so project it onto every type this task may mount before the env
        # builds its render products.
        from env_cfg.camera import template as camera_template

        for table_name in CAMERA_TYPE_TABLES:
            table = getattr(camera_template, table_name, None)
            if table is not None:
                table["resolution"] = (self.camera_width, self.camera_height)

        task_registry = importlib.import_module("task.RoboDojo.task_registry")
        _name, task_class = task_registry.load_task_class(metadata.task_name)
        env = task_class(env_cfg, app)
        # EvalEnv sets this so saved layouts are applied instead of re-randomized.
        env.scene_manager.layout_manager.replay = True
        eval_cfg = dict(env_cfg.eval_cfg)
        obs_config = deepcopy(eval_cfg.get("observation") or {})
        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            obs_config["save_dir"] = str(self.save_dir)
        else:
            # Never write episode scratch into the caller's cwd.
            obs_config["save_dir"] = tempfile.mkdtemp(prefix="robodojo-obs-")
        from env.observation_manager.obs_manager import ObsManager
        from env.seed_manager.seed_manager import SeedManager

        env.obs_manager = ObsManager(
            obs_config=obs_config,
            num_envs=env.num_envs,
            dt=env.dt,
            task_name=metadata.task_name,
            description_cfg=eval_cfg.get("description", {}),
            seeds_per_env=env.env_seed_list,
        )
        seed_cfg = dict(eval_cfg)
        seed_cfg["num_envs"] = 1
        seed_cfg["task_name"] = metadata.task_name
        seed_cfg["config_name"] = self.config_name
        seed_cfg["seed"] = self.eval_seed
        seed_manager = SeedManager(seed_cfg)
        seed_manager.init_eval()
        env.seed_manager = seed_manager
        env.eval_cfg = eval_cfg
        return env

    def _make_environment(
        self, metadata: RoboDojoTaskMetadata, seed: int
    ) -> Any:
        # An injected env_factory owns construction entirely: never assemble the
        # native config and never boot the Kit app in that path (unit tests must
        # run without Isaac Sim).
        if self._env_factory is not None:
            return self._env_factory(metadata, seed, None, None)
        self._env_config = self._build_env_config(metadata)
        self._env_config.sim.seed = [int(seed)]
        app = _ensure_simulation_app(self.repo_root)
        return self._default_env_factory(metadata, seed, self._env_config, app)

    def _close_environment(self) -> None:
        if self._env is not None:
            close = getattr(self._env, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    # BaseEnv.close stops a shared timeline; a second teardown
                    # during a task switch must not lose the new env reference.
                    pass
        self._env = None

    # ------------------------------------------------------------------ reset
    def reset(
        self,
        task_ref: str | tuple[str, int] | RoboDojoTaskMetadata,
        seed: int,
    ) -> Observation:
        if isinstance(seed, bool) or not isinstance(seed, int | np.integer) or seed < 0:
            raise ValueError("seed must be a non-negative integer (Eval_Layout index)")
        seed = int(seed)
        metadata = self.registry.resolve(task_ref)
        rebuild = (
            self._env is None
            or self._metadata is None
            or metadata.task_name != self._metadata.task_name
        )
        if rebuild:
            self._close_environment()
            # The cached planner holds robot objects from the previous env; a
            # rebuilt env (task switch) must resolve fresh ones on next use.
            self._planner = None
            self._env = self._make_environment(metadata, seed)
        env = self._env
        num_layouts = len(env.seed_manager.seed_info)
        if seed >= num_layouts:
            raise ValueError(
                f"seed {seed} is out of range for task {metadata.task_name!r}: "
                f"0 <= seed < {num_layouts} Eval_Layout episodes"
            )
        self._closed = False
        self._metadata = metadata
        self._seed = seed
        self._success_observed_step = None
        # Mirror EvalEnv.reset: pin the layout, run the TaskEnv reset chain, then
        # the eval-side scene warmup, arm origin/init state, and reward init.
        scene_info = env.seed_manager.get_seed_scene_info(seed)
        env.scene_manager.layout_manager.set_saved_layout(0, scene_info)
        env.reset(seed=[seed])
        # ObsManager.initialize binds env-bound managers once per env instance;
        # repeat resets only re-fetch the episode instruction via reset().
        if getattr(env.obs_manager, "env", None) is not env:
            env.obs_manager.initialize(env)
        env.obs_manager.reset()
        self._setup_scene(env)
        env.robot_manager.set_origin_endpose()
        env.robot_manager.set_robot_init_state()
        env.reward_manager.init_state()
        # Register this episode's task conditions exactly once, mirroring
        # run_eval()'s first line. RewardManager.reset() (inside env.reset) has
        # cleared check_list, and get_reward() reports reward 1.0 while every
        # condition list is empty, so a missing registration would mark the very
        # first step() as success. check() appends, so never call run_reward()
        # again for this episode.
        run_reward = getattr(env, "run_reward", None)
        if callable(run_reward):
            run_reward()
        # Competition tasks need one support-arm plan queued before the first
        # action, mirroring run_eval()'s pre-policy interact trigger.
        if getattr(env, "interact", False):
            query_support = getattr(env, "query_support_arm_traj", None)
            if callable(query_support):
                query_support(env_idx=0)
        self._elapsed_steps = 0
        self._last_reward = None
        self._last_terminated = False
        self._last_truncated = False
        self._step_limit = self._resolved_step_limit(env)
        self._codec = self._build_codec(env)
        state = self.get_robot_state()
        self._joint_targets = {arm: np.array(state.joint_positions[arm], copy=True) for arm in self.arms}
        self._gripper_targets = {
            arm: float(state.gripper_positions[arm]) for arm in self.arms
        }
        self._task_context = TaskContext(
            suite=metadata.suite_name,
            task_id=metadata.task_id,
            task_name=metadata.task_name,
            language=self._runtime_language(metadata),
            family=metadata.family,
            metadata={
                "task_ref": metadata.task_ref,
                "variant": metadata.variant,
                "robot_config": metadata.robot_config,
                "data_source": metadata.data_source,
                "seed": seed,
            },
        )
        observation = self.get_observation()
        if self._run_observer is not None:
            self._run_observer.on_reset(observation, metadata.to_manifest_record())
        return observation

    def _setup_scene(self, env: Any) -> None:
        """Apply the saved layout poses and settle, as EvalEnv.setup_scene does."""
        env.scene_manager.apply_saved_poses(env_idx_list=[0])
        stable, _unstable = env.scene_manager.layout_manager.check_layout_stability(env)
        if not stable and 0 in set(_unstable or ()):
            raise RuntimeError(
                f"RoboDojo layout for seed {self._seed} is unstable; pick another seed"
            )
        for _ in range(10):
            env.render()
        for index in range(200):
            env.sim_step()
            if index % 5 == 0:
                env.obs_manager.render_for_capture()
                env.obs_manager.get_obs(env_idx_list=[0])
        contact_monitor = getattr(env, "contact_monitor", None)
        if contact_monitor is not None:
            contact_monitor.clear_buffers()

    def _resolved_step_limit(self, env: Any) -> int | None:
        """Task ``step_lim``, truncated by an explicitly requested horizon."""
        task_limit = getattr(env, "step_lim", None)
        if task_limit is None:
            return self.horizon
        task_limit = int(task_limit)
        if self.horizon is None:
            return task_limit
        return min(task_limit, self.horizon)

    def _build_codec(self, env: Any) -> RoboDojoActionCodec:
        """Read gripper calibration from the live robots (x5 defaults otherwise)."""
        robots = self._target_robots(env)
        if not robots:
            raise RuntimeError("RoboDojo scene has no target arms")
        first = robots[0]
        scale = tuple(getattr(first, "gripper_scale", (-0.01, 0.044)))
        move = getattr(first, "gripper_move", None) or {}
        sign = float(move.get("sign", 1.0))
        mimic = move.get("mimic", (None, 1.0, 0.0))
        return RoboDojoActionCodec(
            self.arms,
            gripper_scale=scale,
            gripper_sign=sign,
            gripper_mimic=(float(mimic[1]), float(mimic[2])),
        )

    def _runtime_language(self, metadata: RoboDojoTaskMetadata) -> str:
        env = self._require_env()
        instruction = getattr(env.obs_manager, "instruction", None)
        if instruction:
            text = str(instruction[0]).strip()
            if text:
                return text
        return metadata.language

    # ----------------------------------------------------------- state and obs
    @staticmethod
    def _target_robots(env: Any) -> list[Any]:
        return [robot for robot in env.robot_manager.robot_list if robot.type == "target"]

    @staticmethod
    def _arm_of(robot: Any) -> str:
        return ROBODOJO_TO_ARMS[str(robot.arm_name)]

    def _origin(self, env: Any) -> np.ndarray:
        return np.asarray(env.env_origins[0], dtype=np.float64).reshape(-1)[:3]

    def get_robot_state(self) -> RobotState:
        env = self._require_env()
        manager = env.robot_manager
        positions: dict[str, np.ndarray] = {}
        velocities: dict[str, np.ndarray] = {}
        end_effectors: dict[str, Pose] = {}
        grippers: dict[str, float] = {}
        robot_keys = {
            str(robot.arm_name): manager.robot_key[index]
            for index, robot in enumerate(manager.robot_list)
        }
        for robot in self._target_robots(env):
            arm = self._arm_of(robot)
            joints = np.asarray(manager.get_joint(robot, env_idx_list=[0])[0], dtype=np.float64)
            key = robot_keys.get(str(robot.arm_name))
            joint_vel = getattr(getattr(key, "data", None), "joint_vel", None)
            if joint_vel is None:
                vels = np.zeros_like(joints)
            else:
                indices = list(robot.arm_joint_indices)
                raw_vel = joint_vel[0][indices]
                vels = np.asarray(
                    raw_vel.cpu() if hasattr(raw_vel, "cpu") else raw_vel, dtype=np.float64
                )
            ee = np.asarray(
                manager.get_real_endpose(robot, env_idx_list=[0], is_relative=True)[0],
                dtype=np.float64,
            )
            measured = np.asarray(
                manager.get_end_effector_real_val(robot, env_idx_list=[0])[0],
                dtype=np.float64,
            )
            assert self._codec is not None
            positions[arm] = joints
            velocities[arm] = vels
            end_effectors[arm] = Pose(
                position=ee[:3],
                quaternion_wxyz=ee[3:7],
                frame=self.BASE_FRAME,
            )
            grippers[arm] = self._codec.measured_gripper(measured)
        return RobotState(
            joint_positions=positions,
            joint_velocities=velocities,
            end_effector_poses=end_effectors,
            gripper_positions=grippers,
            base_frame=self.BASE_FRAME,
            joint_names=dict.fromkeys(self.arms, X5_JOINT_NAMES),
            timestamp_s=self.current_time_s,
            embodiment=self.embodiment,
        )

    def get_task_context(self) -> TaskContext:
        if self._task_context is None:
            raise RuntimeError("reset() must be called before reading task context")
        return self._task_context

    def _camera_observation(
        self, name: str, vision: Mapping[str, Mapping[str, Any]]
    ) -> CameraObservation:
        camera_data = vision[str(name)]
        rgb = np.asarray(camera_data["color"])
        depth = np.asarray(camera_data["depth"], dtype=np.float32)
        intrinsics = np.asarray(camera_data["intrinsic_matrix"], dtype=np.float64)
        extrinsic = np.asarray(camera_data["extrinsic_matrix"], dtype=np.float64).reshape(4, 4)
        base_from_world = np.eye(4, dtype=np.float64)
        base_from_world[:3, 3] = -self._origin(self._require_env())
        # extrinsic is camera-to-world in USD axes; convert to the harness frame.
        camera_transform = base_from_world @ extrinsic @ _IMAGE_FROM_OPENGL
        return CameraObservation(
            rgb=rgb,
            depth_m=depth,
            intrinsics=intrinsics,
            frame=f"camera/{name}",
            camera_pose=matrix_to_pose(camera_transform, frame=self.BASE_FRAME),
            timestamp_s=self.current_time_s,
        )

    def get_observation(self) -> Observation:
        env = self._require_env()
        env.obs_manager.render_for_capture()
        data = env.obs_manager.get_obs(env_idx_list=[0])[0]
        vision = dict(data.get("vision") or {})
        missing = [name for name in CAMERA_NAMES if name not in vision]
        if missing:
            raise RuntimeError(f"RoboDojo observation is missing cameras: {missing}")
        return Observation(
            cameras={name: self._camera_observation(name, vision) for name in CAMERA_NAMES},
            robot_state=self.get_robot_state(),
            task_context=self.get_task_context(),
            timestamp_s=self.current_time_s,
        )

    # ----------------------------------------------------------------- stepping
    def _expand_control(self, control_info: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Spread one action over ``collect_interval`` sim steps as EvalEnv does.

        First 80% of frames interpolate from the measured state to the target,
        the rest hold the target. Grippers interpolate on the joint7 scalar and
        re-derive the mimic joint each frame.
        """
        env = self._require_env()
        manager = env.robot_manager
        interpolation_nums = int(getattr(env.obs_manager, "collect_interval", 0))
        if interpolation_nums <= 0:
            return [copy.deepcopy(dict(control_info))]
        frames = [copy.deepcopy(dict(control_info)) for _ in range(interpolation_nums)]
        # Competition tasks (interact=True) fill env.support_arm_action[0] with
        # per-sim-step control dicts for the support arm (e.g. the competition
        # Franka). EvalEnv.process_control_info merges one queued frame into each
        # interpolated frame and pops it; without this merge the support
        # trajectory accumulates and the support arm never moves (a non-empty
        # queue also blocks the task from generating a new plan).
        support_queue = getattr(env, "support_arm_action", None)
        if support_queue is not None:
            for robot in env.robot_manager.robot_list:
                if robot.type == "target":
                    continue
                for frame_index in range(interpolation_nums):
                    if not support_queue[0]:
                        break
                    frames[frame_index].update(support_queue[0][0])
                    support_queue[0].pop(0)
        for robot in self._target_robots(env):
            arm_key = manager.process_name(robot.arm_name)
            if arm_key in control_info:
                current = np.asarray(
                    manager.get_joint(robot, env_idx_list=[0])[0], dtype=np.float64
                )
                target = np.asarray(control_info[arm_key]["position"], dtype=np.float64)
                interp_count = int(np.floor(interpolation_nums * 0.8))
                for frame_index in range(interp_count):
                    alpha = (frame_index + 1) / (interp_count + 1)
                    frames[frame_index][arm_key]["position"] = (
                        (1 - alpha) * current + alpha * target
                    ).tolist()
                for frame_index in range(interp_count, interpolation_nums):
                    frames[frame_index][arm_key]["position"] = target.tolist()

            gripper_key = manager.process_name(robot.gripper_name)
            if gripper_key in control_info and robot.ee_type == "gripper":
                assert self._codec is not None
                target = float(control_info[gripper_key]["position"][0])
                current = manager.control_manager.get_last_commanded_gripper(0, gripper_key)
                if current is None:
                    measured = np.asarray(
                        manager.get_end_effector_real_val(robot, env_idx_list=[0])[0],
                        dtype=np.float64,
                    )
                    current = float(measured[0]) if measured.size else target
                interp_count = int(np.floor(interpolation_nums * 0.8))
                scale = self._codec.gripper_scale
                mimic = self._codec.gripper_mimic
                for frame_index in range(interp_count):
                    alpha = (frame_index + 1) / (interp_count + 1)
                    value = float(
                        np.clip((1 - alpha) * current + alpha * target, scale[0], scale[1])
                    )
                    frames[frame_index][gripper_key]["position"] = [
                        value,
                        value * mimic[0] + mimic[1],
                    ]
                target_value = float(np.clip(target, scale[0], scale[1]))
                for frame_index in range(interp_count, interpolation_nums):
                    frames[frame_index][gripper_key]["position"] = [
                        target_value,
                        target_value * mimic[0] + mimic[1],
                    ]
        return frames

    def _push_and_settle(self, control_frames: list[dict[str, Any]]) -> None:
        """Run one expanded action to completion (EvalEnv.take_action core loop)."""
        env = self._require_env()
        with env.reward_action_context([0]):
            env.robot_manager.control_manager.push([0], [control_frames])
            while not env.have_empty([0]):
                meta_control = env.robot_manager.control_manager.pop([0])
                env.step(meta_control_list=meta_control)
                env.sim_step(render=False)
            env.reward_manager.step(env_idx_list=[0])
        # Competition tasks (interact=True) drive a support arm through these
        # hooks once per action, after the control settles.
        if getattr(env, "interact", False):
            if hasattr(env, "query_support_arm_traj"):
                env.query_support_arm_traj(env_idx=0)
            if hasattr(env, "check_support_arm_stable"):
                env.check_support_arm_stable(env_idx=0)

    def step(self, action: RobotAction) -> StepResult:
        env = self._require_env()
        if action.embodiment != self.embodiment:
            raise ValueError(
                f"action embodiment {action.embodiment!r} does not match {self.embodiment!r}"
            )
        if self._codec is None:
            raise RuntimeError("RoboDojo codec is unavailable before reset")
        unknown_arms = set(action.arms) - set(self.arms)
        if unknown_arms:
            return StepResult(
                ok=False,
                error=ApiError(
                    ErrorCode.NOT_FOUND,
                    f"unknown RoboDojo arms: {sorted(unknown_arms)}",
                ),
            )
        for arm, command in action.arms.items():
            if command.target.shape != (X5_JOINT_DIMENSION,):
                return StepResult(
                    ok=False,
                    error=ApiError(
                        ErrorCode.INVALID_REQUEST,
                        f"arm {arm!r} commands must have shape ({X5_JOINT_DIMENSION},)",
                    ),
                )
        if self._run_observer is not None:
            self._run_observer.before_step(action)
        state = self.get_robot_state()
        control_info = self._codec.encode(action, state)
        for arm, command in action.arms.items():
            self._joint_targets[arm] = np.array(command.target, copy=True)
            if command.gripper_position is not None:
                self._gripper_targets[arm] = float(command.gripper_position)
        try:
            self._push_and_settle(self._expand_control(control_info))
            self._elapsed_steps += 1
            reward = float(env.reward_manager.get_reward(final_check=False, env_idx_list=[0])[0])
            self._last_reward = reward
            success = reward > SUCCESS_REWARD_THRESHOLD
            if success and self._success_observed_step is None:
                self._success_observed_step = self._elapsed_steps
            self._last_terminated = success
            self._last_truncated = bool(
                self._step_limit is not None and self._elapsed_steps >= int(self._step_limit)
            )
            result = StepResult(
                ok=True,
                observation=self.get_observation(),
                terminated=self._last_terminated,
                truncated=self._last_truncated and not self._last_terminated,
                error=None,
                diagnostics={
                    "control_period_s": self.control_period_s,
                    "step_index": self._elapsed_steps,
                },
            )
        except Exception as exc:
            result = StepResult(
                ok=False,
                error=ApiError(
                    ErrorCode.ADAPTER_FAILED,
                    f"RoboDojo native step failed: {exc}",
                    details={"exception_type": type(exc).__name__},
                ),
            )
        if self._run_observer is not None:
            self._run_observer.after_step(action, result)
        return result

    # ------------------------------------------------------------- trajectories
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
            raise ValueError("trajectory dt_s must equal the RoboDojo control period")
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
            positions = dict(trajectory.joint_positions)
            names = dict(trajectory.joint_names)
            grippers = dict(trajectory.gripper_positions) if trajectory.gripper_positions else None
            count = trajectory.waypoint_count
        if not set(positions).issubset(self.arms):
            raise ValueError("trajectory contains an unavailable arm")
        stale = self._stale_trajectory_result(trajectory, state)
        if stale is not None:
            return stale
        for arm, trajectory_names in names.items():
            if tuple(trajectory_names) != tuple(state.joint_names[arm]):
                raise ValueError(f"trajectory joint_names do not match arm {arm!r}")

        final: Observation | None = None
        steps = 0

        def commands(waypoint: int) -> dict[str, ArmCommand]:
            return {
                arm: ArmCommand(
                    mode="joint_position",
                    target=np.asarray(values[waypoint], dtype=np.float64),
                    gripper_position=(
                        None if grippers is None else float(np.asarray(grippers[arm])[waypoint])
                    ),
                    embodiment=self.embodiment,
                )
                for arm, values in positions.items()
            }

        for waypoint in range(count):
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
                errors = self._joint_errors(final, positions)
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

        return self._settle_to_targets(positions, commands, final, steps)

    def _settle_to_targets(
        self,
        positions: Mapping[str, np.ndarray],
        commands: Callable[[int], dict[str, ArmCommand]],
        final: Observation | None,
        steps: int,
    ) -> ExecutionResult:
        last_waypoint = len(next(iter(positions.values()))) - 1
        errors = self._joint_errors(final, positions) if final is not None else {}
        monitor = TrajectorySettleMonitor(
            max(errors.values()) if errors else 0.0,
            base_steps=TRAJECTORY_MAX_STEPS_PER_WAYPOINT,
        )
        while not monitor.should_stop_for_stall():
            if errors and max(errors.values()) <= TRAJECTORY_TOLERANCE_RAD:
                break
            result = self.step(RobotAction(commands(last_waypoint)))
            if not result.ok or result.observation is None:
                return ExecutionResult(
                    ok=False,
                    steps_executed=steps,
                    final_observation=final,
                    error=result.error,
                )
            steps += 1
            final = result.observation
            errors = self._joint_errors(final, positions)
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
            monitor.record_step(max(errors.values()) if errors else 0.0)
        if errors and max(errors.values()) > TRAJECTORY_TOLERANCE_RAD:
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
            diagnostics={"joint_error_rad": errors if final is not None else {}},
        )

    @staticmethod
    def _joint_errors(
        final: Observation | None, positions: Mapping[str, np.ndarray]
    ) -> dict[str, float]:
        if final is None:
            return {}
        return {
            arm: float(np.max(np.abs(final.robot_state.joint_positions[arm] - values[-1])))
            for arm, values in positions.items()
        }

    # ---------------------------------------------------------------- grippers
    def set_grippers(self, positions: Mapping[str, float]) -> ExecutionResult:
        if not isinstance(positions, Mapping) or set(positions) != set(self.arms):
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(
                    ErrorCode.INVALID_REQUEST,
                    "positions must name every RoboDojo arm exactly once",
                ),
            )
        for arm, value in positions.items():
            numeric = float(value)
            if not np.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
                return ExecutionResult(
                    ok=False,
                    steps_executed=0,
                    error=ApiError(
                        ErrorCode.INVALID_REQUEST,
                        f"gripper position for {arm!r} must be finite and in [0, 1]",
                    ),
                )
        state = self.get_robot_state()
        result = self.step(
            RobotAction(
                arms={
                    arm: ArmCommand(
                        "joint_position",
                        self._joint_targets.get(arm, state.joint_positions[arm]),
                        float(positions[arm]),
                        embodiment=self.embodiment,
                    )
                    for arm in self.arms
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
                error=ApiError(
                    ErrorCode.INVALID_REQUEST,
                    "gripper position must be finite and in [0, 1]",
                ),
            )
        self._gripper_targets[arm] = numeric
        result: StepResult | None = None
        final: Observation | None = None
        steps = 0
        for _ in range(GRIPPER_SETTLE_STEPS):
            state = self.get_robot_state()
            result = self.step(
                RobotAction(
                    arms={
                        arm: ArmCommand(
                            "joint_position",
                            self._joint_targets.get(arm, state.joint_positions[arm]),
                            numeric,
                            embodiment=self.embodiment,
                        )
                    }
                )
            )
            steps += 1
            if not result.ok or result.observation is None:
                break
            final = result.observation
            if abs(final.robot_state.gripper_positions[arm] - numeric) <= GRIPPER_TOLERANCE:
                break
            if result.terminated or result.truncated:
                break
        assert result is not None
        terminal = result.terminated or result.truncated
        return ExecutionResult(
            ok=result.ok and not terminal,
            steps_executed=steps if result.ok else steps - 1,
            final_observation=final,
            terminated=result.terminated,
            truncated=result.truncated,
            error=result.error
            or (self._terminal_error(result.terminated, result.truncated) if terminal else None),
        )

    # ------------------------------------------------------------------ misc API
    def get_planning_context(self) -> RobotPlanningContext:
        """Return the dual x5 chain calibration without any task state."""
        return RobotPlanningContext(
            embodiment=self.embodiment,
            model="dual_x5",
            joint_names=dict.fromkeys(self.arms, X5_JOINT_NAMES),
            base_transforms={arm: np.eye(4, dtype=np.float64) for arm in self.arms},
            end_effector_links=dict.fromkeys(self.arms, "link6"),
        )

    def check_success(self) -> bool:
        """Read the official task predicate without registering or advancing it.

        run_reward() was already called once at reset() and check() appends, so
        re-running it here would stack duplicate condition groups. This mirrors
        run_eval()'s terminal read: get_reward(final_check=True) only.
        """
        env = self._require_env()
        reward = float(env.reward_manager.get_reward(final_check=True, env_idx_list=[0])[0])
        return reward > SUCCESS_REWARD_THRESHOLD

    def compute_reward(self) -> float | None:
        return self._last_reward

    def get_task_metadata(self) -> Mapping[str, object]:
        return MappingProxyType(self.metadata.to_manifest_record())

    def get_controller_metadata(self) -> Mapping[str, object]:
        return MappingProxyType(
            {
                "arm_names": self.arms,
                "arm_robodojo_names": {arm: ARMS_TO_ROBODOJO[arm] for arm in self.arms},
                "base_frame": self.BASE_FRAME,
                "camera_names": CAMERA_NAMES,
                "control_frequency_hz": self.control_frequency,
                "control_period_s": self.control_period_s,
                "gripper_semantics": {
                    "normalized": "0=closed, 1=open",
                    "native": "joint7 position in gripper_scale range (mimic joint8 = joint7*mimic[1]+mimic[2])",
                },
                "joint_dimension": X5_JOINT_DIMENSION,
                "joint_names": X5_JOINT_NAMES,
                "num_layouts": len(self._require_env().seed_manager.seed_info)
                if self._env is not None
                else None,
                "seed_semantics": "Eval_Layout index; also seeds the simulation RNG",
                "supported_action_modes": ("joint_position",),
            }
        )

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

    def close(self) -> None:
        if self._closed:
            return
        self._close_environment()
        self._closed = True


BASE_FRAME = RoboDojoAdapter.BASE_FRAME

__all__ = [
    "ARMS_TO_ROBODOJO",
    "BASE_FRAME",
    "CAMERA_NAMES",
    "X5_JOINT_NAMES",
    "RoboDojoAdapter",
    "close_simulation_app",
]
