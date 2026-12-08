"""RoboDojo registry, codec, and adapter unit tests (no Isaac Sim required)."""

from __future__ import annotations

from collections import defaultdict, deque
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from cap_harness.contracts import (
    ArmCommand,
    Pose,
    RobotAction,
    RobotState,
    Trajectory,
)
from cap_harness.robodojo.adapter import RoboDojoAdapter
from cap_harness.robodojo.codec import (
    DEFAULT_GRIPPER_SCALE,
    RoboDojoActionCodec,
    gripper_command,
    native_gripper_to_normalized,
    normalized_gripper_to_native,
)
from cap_harness.robodojo.registry import (
    DIMENSION_TASKS,
    REPO_ROOT,
    RoboDojoTaskMetadata,
    RoboDojoTaskRegistry,
    normalize_dimension,
)


def _home_state(
    joints: tuple[float, ...] = (0.1, -0.4, 0.2, -1.2, 0.3, 0.4),
    gripper: float = 1.0,
) -> RobotState:
    return RobotState(
        joint_positions={"primary": np.array(joints), "secondary": np.array(joints)},
        joint_velocities={"primary": np.zeros(6), "secondary": np.zeros(6)},
        end_effector_poses={
            arm: Pose(
                position=np.zeros(3),
                quaternion_wxyz=np.array((1.0, 0.0, 0.0, 0.0)),
                frame="robodojo_base",
            )
            for arm in ("primary", "secondary")
        },
        gripper_positions={"primary": gripper, "secondary": gripper},
        base_frame="robodojo_base",
        joint_names={
            arm: tuple(f"joint{i}" for i in range(1, 7)) for arm in ("primary", "secondary")
        },
        embodiment="robodojo",
    )


# --------------------------------------------------------------------- registry
@pytest.mark.skipif(not REPO_ROOT.exists(), reason="third_party/RoboDojo not provisioned")
class TestRoboDojoRegistry:
    def test_discovers_all_54_runnable_tasks(self) -> None:
        registry = RoboDojoTaskRegistry()
        tasks = registry.tasks
        assert len(tasks) == 54
        assert sum(1 for task in tasks if task.variant == "standard") == 42
        assert sum(1 for task in tasks if task.variant == "random") == 12

    def test_dimension_counts_cover_base_and_random_variants(self) -> None:
        registry = RoboDojoTaskRegistry()
        counts = {name: len(registry.enumerate_tasks(name)) for name in DIMENSION_TASKS}
        assert counts == {
            "generalization": 24,  # 12 base + 12 *_random
            "memory": 6,
            "precision": 8,
            "long-horizon": 8,
            "open": 8,
        }
        assert len(registry.enumerate_tasks("all")) == 54

    def test_preserves_upstream_task_name_casing(self) -> None:
        names = set(RoboDojoTaskRegistry().available_tasks)
        assert {"play_Xylophone", "push_T", "push_T_random", "swap_T"} <= names
        assert "play_xylophone" not in names

    def test_resolves_by_name_suite_and_all(self) -> None:
        registry = RoboDojoTaskRegistry()
        by_name = registry.resolve("stack_bowls")
        by_case = registry.resolve("Stack_Bowls")
        assert by_name is by_case
        assert by_name.dimension == "generalization"
        by_ref = registry.resolve("generalization:0")
        assert by_ref.task_name in DIMENSION_TASKS["generalization"]
        assert registry.resolve(("all", 0)).task_name == registry.tasks[0].task_name
        assert normalize_dimension("long") == "long-horizon"
        assert normalize_dimension("gen") == "generalization"

    def test_task_index_settings_flow_into_metadata(self) -> None:
        registry = RoboDojoTaskRegistry()
        fill = registry.resolve("fill_egg_holder")
        assert fill.render_interval == 5
        assert fill.robot_self_collision is False
        assert fill.data_source == "teleop"
        hang = registry.resolve("hang_mugs")
        assert hang.eval_nums == 25
        assert hang.data_source == "teleop"
        for competition_task in (
            "imitate_sorting_sequence",
            "make_kong",
            "play_tic_tac_toe",
        ):
            assert registry.resolve(competition_task).robot_config == (
                "dual_x5_and_franka_competition"
            )
        assert registry.resolve("stack_bowls").robot_config == "dual_x5"

    def test_random_variant_inherits_base_dimension(self) -> None:
        registry = RoboDojoTaskRegistry()
        base = registry.resolve("fold_clothes")
        random = registry.resolve("fold_clothes_random")
        assert base.dimension == random.dimension == "generalization"
        assert random.variant == "random"

    def test_resolution_errors(self) -> None:
        registry = RoboDojoTaskRegistry()
        from cap_harness.robodojo.registry import RoboDojoRegistryError

        with pytest.raises(RoboDojoRegistryError):
            registry.resolve("not_a_task")
        with pytest.raises(RoboDojoRegistryError):
            registry.resolve("generalization:999")
        with pytest.raises(RoboDojoRegistryError):
            normalize_dimension("not-a-dimension")


# ----------------------------------------------------------------------- codec
class TestRoboDojoCodec:
    def test_gripper_normalized_native_roundtrip(self) -> None:
        assert normalized_gripper_to_native(0.0) == pytest.approx(DEFAULT_GRIPPER_SCALE[0])
        assert normalized_gripper_to_native(1.0) == pytest.approx(DEFAULT_GRIPPER_SCALE[1])
        for value in (0.0, 0.25, 0.5, 0.9, 1.0):
            native = normalized_gripper_to_native(value)
            assert native_gripper_to_normalized(native) == pytest.approx(value)
        # sign == -1 reverses the interval.
        reversed_native = normalized_gripper_to_native(1.0, scale=(0.0, 0.05), sign=-1.0)
        assert reversed_native == pytest.approx(0.0)

    def test_gripper_command_derives_mimic_joint(self) -> None:
        native, mimic = gripper_command(0.5)
        assert native == pytest.approx(0.017)
        assert mimic == pytest.approx(native)

    def _action(self, **overrides: Any) -> RobotAction:
        return RobotAction(
            arms={
                arm: ArmCommand(
                    "joint_position",
                    np.array(overrides.get(f"{arm}_target", np.full(6, 0.2))),
                    overrides.get(f"{arm}_gripper", 0.5),
                    embodiment="robodojo",
                )
                for arm in ("primary", "secondary")
            }
        )

    def test_encode_builds_both_arm_control_keys(self) -> None:
        codec = RoboDojoActionCodec()
        control = codec.encode(self._action(), _home_state())
        assert set(control) == {
            "left_arm_joint_state",
            "left_ee_joint_state",
            "right_arm_joint_state",
            "right_ee_joint_state",
        }
        assert control["left_arm_joint_state"]["position"].shape == (6,)
        native, mimic = control["right_ee_joint_state"]["position"]
        assert native == pytest.approx(0.017)
        assert mimic == pytest.approx(native)

    def test_encode_holds_missing_arms_at_measured_state(self) -> None:
        codec = RoboDojoActionCodec()
        state = _home_state(gripper=0.25)
        partial = RobotAction(
            arms={
                "primary": ArmCommand(
                    "joint_position", np.zeros(6), 0.75, embodiment="robodojo"
                )
            }
        )
        control = codec.encode(partial, state)
        np.testing.assert_allclose(
            control["right_arm_joint_state"]["position"], state.joint_positions["secondary"]
        )
        native = control["right_ee_joint_state"]["position"][0]
        assert native_gripper_to_normalized(native) == pytest.approx(0.25)

    def test_encode_rejects_unknown_arms_and_bad_values(self) -> None:
        codec = RoboDojoActionCodec(("primary",))
        with pytest.raises(ValueError):
            codec.encode(self._action(), _home_state())
        from cap_harness.contracts import ArmCommand as _ArmCommand

        with pytest.raises(ValueError):
            codec.encode(
                RobotAction(arms={"primary": _ArmCommand("joint_position", np.zeros(5), embodiment="robodojo")}),
                _home_state(),
            )

    def test_measured_gripper_normalizes_primary_joint(self) -> None:
        codec = RoboDojoActionCodec()
        measured = codec.measured_gripper([DEFAULT_GRIPPER_SCALE[1], DEFAULT_GRIPPER_SCALE[1]])
        assert measured == pytest.approx(1.0)


# --------------------------------------------------------------------- adapter
def _fake_robot(arm_name: str, gripper_name: str) -> SimpleNamespace:
    return SimpleNamespace(
        type="target",
        robot_type="arm",
        robot_name="x5",
        arm_name=arm_name,
        gripper_name=gripper_name,
        ee_type="gripper",
        ee_link_name="link6",
        gripper_scale=[-0.01, 0.044],
        gripper_move={"base": "joint7", "sign": 1.0, "mimic": ["joint8", 1.0, 0.0]},
        arm_joint_indices=[0, 1, 2, 3, 4, 5],
        gripper_joint_indices=[6, 7],
        arm_joints_name=[f"joint{i}" for i in range(1, 7)],
        entity_origin_pose=[-0.3, -0.45, 0.765, 0.707, 0.0, 0.0, 0.707],
        curobo_yml_path="/fake/Assets/Robots/x5/curobo.yml",
    )


class _FakeControlManager:
    def __init__(self) -> None:
        self.queues: dict[int, deque] = defaultdict(deque)
        self.last_gripper: dict[tuple[int, str], float] = {}

    def push(self, env_idx_list, control_info_list) -> None:
        for env_idx, frames in zip(env_idx_list, control_info_list, strict=True):
            self.queues[env_idx].extend(frames)

    def pop(self, env_idx_list):
        return [self.queues[env_idx].popleft() for env_idx in env_idx_list]

    def get_empty(self, env_idx_list=None):
        # Real ControlManager.get_empty returns envs whose control queue is EMPTY;
        # EvalEnv loops `while not have_empty(...)` until every queue drains.
        return [idx for idx in (env_idx_list or ()) if not self.queues[idx]]

    def get_last_commanded_gripper(self, env_idx, key):
        return self.last_gripper.get((env_idx, key))


class _FakeRobotManager:
    def __init__(self) -> None:
        # Competition config shape: two target x5 arms plus one non-target
        # support arm (EvalEnv.process_control_info only merges support-arm
        # frames for robots whose type != "target").
        support_arm = _fake_robot("support_arm0", "support_ee0")
        support_arm.type = "support"
        self.robot_list = [
            _fake_robot("left_arm", "left_ee"),
            _fake_robot("right_arm", "right_ee"),
            support_arm,
        ]
        self.control_manager = _FakeControlManager()
        self.joints = {robot.arm_name: np.array([0.1, -0.4, 0.2, -1.2, 0.3, 0.4]) for robot in self.robot_list}
        self.grippers = {robot.arm_name: np.array([0.044, 0.044]) for robot in self.robot_list}
        self.velocities = {robot.arm_name: np.zeros(6) for robot in self.robot_list}
        # robot_key[i] backs joint_vel reads in adapter.get_robot_state().
        self.robot_key = [
            SimpleNamespace(data=SimpleNamespace(joint_vel=np.zeros((1, 8))))
            for _ in self.robot_list
        ]
        self.origin_endpose_calls = 0
        self.init_state_calls = 0

    @staticmethod
    def process_name(name: str) -> str:
        return name if name.endswith("_state") else f"{name}_joint_state"

    def get_joint(self, robot, env_idx_list=None):
        return {0: self.joints[robot.arm_name].copy()}

    def get_end_effector_real_val(self, robot, env_idx_list=None):
        return {0: self.grippers[robot.arm_name].copy()}

    def get_real_endpose(self, robot, env_idx_list=None, is_relative=True):
        return {0: np.array([0.1, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0])}

    def set_origin_endpose(self) -> None:
        self.origin_endpose_calls += 1

    def set_robot_init_state(self, env_idx_list=None) -> None:
        self.init_state_calls += 1


class _FakeObsManager:
    def __init__(self) -> None:
        self.collect_interval = 10.0
        self.instruction = ["Stack three bowls on the table."]
        self.capture_calls = 0
        self.obs_calls = 0
        self.height, self.width = 24, 32

    def _frame(self) -> dict[str, Any]:
        rng = np.random.default_rng(0)
        intrinsics = np.array(
            [[30.0, 0.0, self.width / 2], [0.0, 30.0, self.height / 2], [0.0, 0.0, 1.0]]
        )
        vision = {}
        for name in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            vision[name] = {
                "color": rng.integers(0, 255, size=(self.height, self.width, 3), dtype=np.uint8),
                "depth": np.full((self.height, self.width), 0.75, dtype=np.float32),
                "intrinsic_matrix": intrinsics,
                "extrinsic_matrix": np.eye(4),
            }
        return {"vision": vision}

    def initialize(self, env) -> None:
        pass

    def reset(self) -> None:
        pass

    def render_for_capture(self) -> None:
        self.capture_calls += 1

    def get_obs(self, env_idx_list=None):
        self.obs_calls += 1
        return [self._frame() for _ in env_idx_list]


class _FakeRewardManager:
    """Faithful RewardManager semantics: an unregistered episode reports 1.0.

    Upstream get_reward() returns reward 1.0 while check_list/final_check_list/
    trigger_check_list are all empty (run_eval registers conditions once per
    episode). Keeping that behavior in the fake means a regression that skips
    the reset-time run_reward() registration surfaces here as a bogus
    first-step success instead of passing silently.
    """

    def __init__(self) -> None:
        self.registered = False
        self.reward = 0.0
        self.step_calls = 0
        self.init_calls = 0

    def init_state(self) -> None:
        self.init_calls += 1

    def step(self, env_idx_list=None) -> None:
        self.step_calls += 1

    def get_reward(self, final_check=True, env_idx_list=None):
        return [1.0 if not self.registered else self.reward]


class _FakeLayoutManager:
    def __init__(self) -> None:
        self.saved_layouts: dict[int, Any] = {}
        self.stable = True

    def set_saved_layout(self, env_idx: int, info: Any) -> None:
        self.saved_layouts[env_idx] = info

    def check_layout_stability(self, env) -> tuple[bool, list[int]]:
        return self.stable, [] if self.stable else [0]


class _FakeSceneManager:
    def __init__(self) -> None:
        self.layout_manager = _FakeLayoutManager()
        self.applied_poses = 0

    def apply_saved_poses(self, env_idx_list) -> None:
        self.applied_poses += 1


class _FakeRoboDojoEnv:
    def __init__(self, num_layouts: int = 25) -> None:
        self.robot_manager = _FakeRobotManager()
        self.obs_manager = _FakeObsManager()
        self.reward_manager = _FakeRewardManager()
        self.scene_manager = _FakeSceneManager()
        self.seed_manager = SimpleNamespace(
            seed_info={index: {"scene_layout": f"layout_{index}"} for index in range(num_layouts)},
            get_seed_scene_info=lambda seed: {"scene_layout": f"layout_{seed}"},
        )
        self.step_lim = 800
        self.dt = 0.004
        self.env_origins = np.array([[0.0, 0.0, 0.0]])
        # Competition-task surface: interact=True tasks own a support-arm
        # control queue filled by query_support_arm_traj (one dict per sim step).
        self.interact = False
        self.support_arm_action: list[list[dict]] = [[]]
        self.query_calls = 0
        self.stable_calls = 0
        self.support_frames_applied = 0
        self.reset_calls: list[list[int]] = []
        self.sim_steps = 0
        self.renders = 0
        self.control_steps = 0
        self.run_reward_calls = 0
        self.closed = False

    def reset(self, seed=None, options=None) -> None:
        self.reset_calls.append(list(seed or []))

    def step(self, meta_control_list=None) -> None:
        self.control_steps += 1
        frame = meta_control_list[0]
        if "support_arm0_joint_state" in frame:
            self.support_frames_applied += 1
        for robot in self.robot_manager.robot_list:
            arm_key = self.robot_manager.process_name(robot.arm_name)
            gripper_key = self.robot_manager.process_name(robot.gripper_name)
            if arm_key in frame:
                self.robot_manager.joints[robot.arm_name] = np.asarray(frame[arm_key]["position"])
            if gripper_key in frame:
                native = float(frame[gripper_key]["position"][0])
                self.robot_manager.grippers[robot.arm_name] = np.array([native, native])
                self.robot_manager.control_manager.last_gripper[(0, gripper_key)] = native

    def sim_step(self, render: bool = True) -> None:
        self.sim_steps += 1

    def render(self) -> None:
        self.renders += 1

    def have_empty(self, env_idx_list=None) -> bool:
        return len(self.robot_manager.control_manager.get_empty(env_idx_list)) != 0

    @contextmanager
    def reward_action_context(self, env_idx_list):
        yield

    def run_reward(self) -> None:
        self.run_reward_calls += 1
        # run_reward() registers this episode's condition groups exactly once,
        # mirroring RewardManager.check() appending into a freshly reset state.
        self.reward_manager.registered = True

    def query_support_arm_traj(self, env_idx: int = 0) -> None:
        self.query_calls += 1
        # Mirror the competition tasks: one support control dict per sim step.
        self.support_arm_action[env_idx].extend(
            {"support_arm0_joint_state": {"position": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0]}}
            for _ in range(int(self.obs_manager.collect_interval))
        )

    def check_support_arm_stable(self, env_idx: int = 0) -> None:
        self.stable_calls += 1

    def close(self) -> None:
        self.closed = True


def _adapter_registry() -> RoboDojoTaskRegistry:
    stack_bowls = RoboDojoTaskMetadata(
        task_name="stack_bowls",
        dimension="generalization",
        variant="standard",
        task_id=0,
        language="Complete the RoboDojo task stack_bowls.",
    )
    hang_mugs = RoboDojoTaskMetadata(
        task_name="hang_mugs",
        dimension="generalization",
        variant="standard",
        task_id=1,
        language="Complete the RoboDojo task hang_mugs.",
    )
    return RoboDojoTaskRegistry(tasks=(stack_bowls, hang_mugs))


def _adapter(env: _FakeRoboDojoEnv | None = None) -> tuple[RoboDojoAdapter, _FakeRoboDojoEnv]:
    fake_env = env or _FakeRoboDojoEnv()
    adapter = RoboDojoAdapter(
        registry=_adapter_registry(),
        env_factory=lambda metadata, seed, env_cfg, app: fake_env,
    )
    return adapter, fake_env


def _hold_action(gripper: float = 1.0) -> RobotAction:
    return RobotAction(
        arms={
            arm: ArmCommand(
                "joint_position",
                np.array([0.1, -0.4, 0.2, -1.2, 0.3, 0.4]),
                gripper,
                embodiment="robodojo",
            )
            for arm in ("primary", "secondary")
        }
    )


class TestRoboDojoAdapterLifecycle:
    def test_reset_observation_contract(self) -> None:
        adapter, env = _adapter()
        observation = adapter.reset("stack_bowls", 0)
        assert env.reset_calls == [[0]]
        assert env.scene_manager.layout_manager.saved_layouts[0] == {"scene_layout": "layout_0"}
        assert env.robot_manager.origin_endpose_calls == 1
        assert env.robot_manager.init_state_calls == 1
        assert env.reward_manager.init_calls == 1
        # reset() must register this episode's task conditions exactly once
        # (EvalEnv.run_eval's first line); an unregistered reward manager
        # reports reward 1.0 and every step would look successful.
        assert env.run_reward_calls == 1
        assert env.reward_manager.registered is True
        assert set(observation.cameras) == {"cam_head", "cam_left_wrist", "cam_right_wrist"}
        for name, camera in observation.cameras.items():
            assert camera.rgb.shape == (24, 32, 3)
            assert camera.rgb.dtype == np.uint8
            assert camera.depth_m.shape == (24, 32)
            # CameraObservation normalizes depth to float64 metres by contract.
            assert camera.depth_m.dtype == np.float64
            assert bool(np.all(np.isfinite(camera.depth_m)))
            assert bool(np.all(camera.depth_m >= 0.0))
            assert camera.intrinsics.shape == (3, 3)
            assert camera.frame == f"camera/{name}"
            assert camera.camera_pose.frame == adapter.BASE_FRAME
        state = observation.robot_state
        assert set(state.arms) == {"primary", "secondary"}
        for arm in state.arms:
            assert state.joint_positions[arm].shape == (6,)
            assert state.joint_velocities[arm].shape == (6,)
            assert state.gripper_positions[arm] == pytest.approx(1.0)
            assert state.end_effector_poses[arm].frame == adapter.BASE_FRAME
        assert state.joint_names["primary"] == tuple(f"joint{i}" for i in range(1, 7))
        context = adapter.get_task_context()
        assert context.task_name == "stack_bowls"
        assert context.language == "Stack three bowls on the table."
        assert adapter.num_layouts == 25

    def test_seed_selects_layout_and_validates_range(self) -> None:
        adapter, env = _adapter()
        adapter.reset("stack_bowls", 7)
        assert env.scene_manager.layout_manager.saved_layouts[0] == {"scene_layout": "layout_7"}
        with pytest.raises(ValueError):
            adapter.reset("stack_bowls", 25)
        with pytest.raises(ValueError):
            adapter.reset("stack_bowls", -1)

    def test_task_switch_rebuilds_env_same_task_reuses(self) -> None:
        adapter, env = _adapter()
        adapter.reset("stack_bowls", 0)
        adapter.reset("stack_bowls", 1)
        assert not env.closed
        assert adapter.native_env is env
        adapter.reset("hang_mugs", 0)
        assert env.closed

    def test_step_latches_success_without_early_stop(self) -> None:
        adapter, env = _adapter()
        adapter.reset("stack_bowls", 0)
        # Regression: before the reset-time run_reward() registration, an
        # unregistered reward manager reported 1.0 and this first step was
        # misjudged as success. The registered fake reports the real 0.0.
        assert env.run_reward_calls == 1
        result = adapter.step(_hold_action())
        assert result.ok
        assert result.observation is not None
        assert not result.terminated
        assert adapter.success_observed_step is None
        # Stepping must not re-register conditions.
        assert env.run_reward_calls == 1
        env.reward_manager.reward = 1.0
        result = adapter.step(_hold_action())
        assert result.terminated
        assert adapter.success_observed_step == 2
        # Disturbing the scene afterwards does not unlatch the evaluator view.
        env.reward_manager.reward = 0.0
        result = adapter.step(_hold_action())
        assert adapter.success_observed_step == 2

    def test_step_rejects_foreign_embodiment_and_unknown_arms(self) -> None:
        adapter, _env = _adapter()
        adapter.reset("stack_bowls", 0)
        foreign = RobotAction(
            arms={
                "primary": ArmCommand(
                    "joint_position", np.zeros(7), embodiment="robocasa365"
                )
            }
        )
        with pytest.raises(ValueError):
            adapter.step(foreign)
        unknown = RobotAction(
            arms={"third": ArmCommand("joint_position", np.zeros(6), embodiment="robodojo")}
        )
        result = adapter.step(unknown)
        assert not result.ok
        assert result.error is not None

    def test_step_expands_control_over_collect_interval(self) -> None:
        adapter, env = _adapter()
        adapter.reset("stack_bowls", 0)
        adapter.step(_hold_action())
        # One action spans collect_interval sim frames.
        assert env.control_steps == 10
        assert env.reward_manager.step_calls == 1
        gripper_native = env.robot_manager.grippers["left_arm"][0]
        assert gripper_native == pytest.approx(0.044)

    def test_interact_support_arm_frames_merge_and_drain(self) -> None:
        env = _FakeRoboDojoEnv()
        env.interact = True
        adapter, env = _adapter(env)
        adapter.reset("stack_bowls", 0)
        # run_eval's pre-policy trigger queued one support plan before step 1.
        assert env.query_calls == 1
        assert len(env.support_arm_action[0]) == 10
        result = adapter.step(_hold_action())
        assert result.ok
        # The pre-queued plan was merged into every interpolated control frame
        # and consumed (EvalEnv.process_control_info semantics).
        assert env.support_frames_applied == 10
        # The per-action trigger regenerated the next plan and ran the
        # stability check after the control settled.
        assert env.query_calls == 2
        assert env.stable_calls == 1
        assert len(env.support_arm_action[0]) == 10

    def test_execute_trajectory_settles_and_reports_errors(self) -> None:
        adapter, env = _adapter()
        observation = adapter.reset("stack_bowls", 0)
        start = observation.robot_state
        target = np.array([[0.2, -0.4, 0.2, -1.2, 0.3, 0.4]])
        trajectory = Trajectory(
            joint_positions=target,
            dt_s=adapter.control_period_s,
            joint_names=start.joint_names["primary"],
            planner="test",
            collision_aware=False,
            expected_start=start,
            arm="primary",
            gripper_positions=np.array([1.0]),
            embodiment="robodojo",
        )
        result = adapter.execute_trajectory(trajectory)
        assert result.ok, result.error
        assert result.final_observation is not None
        np.testing.assert_allclose(
            result.final_observation.robot_state.joint_positions["primary"], target[0], atol=1e-9
        )
        stale = Trajectory(
            joint_positions=target,
            dt_s=adapter.control_period_s,
            joint_names=start.joint_names["primary"],
            planner="test",
            collision_aware=False,
            expected_start=_home_state(joints=(9.0, 9.0, 9.0, 9.0, 9.0, 9.0)),
            arm="primary",
            embodiment="robodojo",
        )
        stale_result = adapter.execute_trajectory(stale)
        assert not stale_result.ok

    def test_set_gripper_and_grippers(self) -> None:
        adapter, env = _adapter()
        adapter.reset("stack_bowls", 0)
        result = adapter.set_gripper(0.0, arm="primary")
        assert result.ok, result.error
        assert result.final_observation is not None
        measured = result.final_observation.robot_state.gripper_positions["primary"]
        assert measured == pytest.approx(0.0, abs=0.05)
        result = adapter.set_grippers({"primary": 1.0, "secondary": 1.0})
        assert result.ok
        bad = adapter.set_grippers({"primary": 1.0})
        assert not bad.ok
        missing_arm = adapter.set_gripper(1.0, arm="third")
        assert not missing_arm.ok

    def test_check_success_reads_predicate_without_reregistering(self) -> None:
        adapter, env = _adapter()
        adapter.reset("stack_bowls", 0)
        assert env.run_reward_calls == 1
        assert adapter.check_success() is False
        # check_success() is a pure read: no extra run_reward() (check()
        # appends, so a re-run would stack duplicate condition groups).
        assert env.run_reward_calls == 1
        env.reward_manager.reward = 1.0
        assert adapter.check_success() is True
        assert env.run_reward_calls == 1

    def test_planning_context(self) -> None:
        adapter, _env = _adapter()
        context = adapter.get_planning_context()
        assert context.model == "dual_x5"
        assert set(context.arms) == {"primary", "secondary"}
        assert context.joint_names["primary"] == tuple(f"joint{i}" for i in range(1, 7))
        assert context.end_effector_links["primary"] == "link6"

    def test_close_is_idempotent_and_app_survives(self) -> None:
        adapter, env = _adapter()
        adapter.reset("stack_bowls", 0)
        adapter.close()
        adapter.close()
        assert env.closed
        from cap_harness.robodojo import adapter as adapter_module

        assert adapter_module._SIMULATION_APP is None

    def test_adapter_satisfies_environment_adapter_protocol(self) -> None:
        from cap_harness.protocols import EnvironmentAdapter

        adapter, _env = _adapter()
        assert isinstance(adapter, EnvironmentAdapter)


# ------------------------------------------------------------------- planning
class _FakeCuroboPlanner:
    """Stand-in for env.planner_manager.curobo_planner.CuroboPlanner."""

    def __init__(
        self,
        *,
        ik: object = None,
        paths: list[np.ndarray] | None = None,
        joint_paths: list[np.ndarray] | None = None,
    ) -> None:
        self.ik = ik
        self.paths = list(paths or [])
        self.joint_paths = list(joint_paths or [])
        self.calls: list[str] = []
        self.real_robot_poses: list[list[float]] = []

    def solve_ik_to_joint(self, current, target, real_robot_pose, num_seeds: int = 32):
        del num_seeds
        self.calls.append("ik")
        self.real_robot_poses.append(list(real_robot_pose))
        if self.ik is None:
            return {"status": "Fail"}
        return {"status": "Success", "joint_value": np.asarray(self.ik, dtype=np.float64)}

    def plan_path(self, current, target, real_robot_pose, constraint_pose=None):
        del constraint_pose
        self.calls.append("path")
        self.real_robot_poses.append(list(real_robot_pose))
        if not self.paths:
            return {"status": "Fail"}
        return {"status": "Success", "position": np.asarray(self.paths.pop(0), dtype=np.float64)}

    def plan_joint(self, start, goal):
        self.calls.append("joint")
        if not self.joint_paths:
            return {"status": "Fail"}
        return {"status": "Success", "position": np.asarray(self.joint_paths.pop(0), dtype=np.float64)}


def _restarted_adapter() -> tuple[RoboDojoAdapter, _FakeRoboDojoEnv]:
    adapter, env = _adapter()
    adapter.reset("stack_bowls", 0)
    return adapter, env


def test_resample_waypoints_maps_planner_grid_to_control_ticks() -> None:
    from cap_harness.robodojo.planning import resample_waypoints

    source = np.arange(51, dtype=np.float64)[:, None]  # 51 rows at 4 ms = 0.2 s
    resampled = resample_waypoints(source, source_dt=0.004, target_dt=0.04)
    assert resampled.shape == (6, 1)  # 25 Hz ticks over the same duration
    assert resampled[0, 0] == 0.0
    assert resampled[-1, 0] == 50.0
    np.testing.assert_allclose(
        resampled[:, 0], [0.0, 10.0, 20.0, 30.0, 40.0, 50.0], atol=1e-9
    )
    single = resample_waypoints(np.zeros((1, 6)), source_dt=0.004, target_dt=0.04)
    assert single.shape == (1, 6)


def test_planner_solve_ik_uses_arm_base_pose() -> None:
    from cap_harness.robodojo.planning import PLANNER_NAME, RoboDojoPlanner

    adapter, _env = _restarted_adapter()
    fake = _FakeCuroboPlanner(ik=np.full(6, 0.25))
    planner = RoboDojoPlanner(adapter, planner_factory=lambda robot: fake)
    state = adapter.get_robot_state()
    target = state.end_effector_poses["primary"]
    result = planner.solve_ik(target, state, arm="primary")
    assert result.ok, result.error
    np.testing.assert_allclose(result.joint_positions, np.full(6, 0.25))
    assert result.diagnostics["provider"] == PLANNER_NAME
    assert fake.calls == ["ik"]
    # The planner converts through the arm's live base pose, not the env origin.
    assert fake.real_robot_poses[0] == [-0.3, -0.45, 0.765, 0.707, 0.0, 0.0, 0.707]


def test_planner_ik_failures_are_typed() -> None:
    from cap_harness.contracts import Pose
    from cap_harness.robodojo.planning import RoboDojoPlanner

    adapter, _env = _restarted_adapter()
    planner = RoboDojoPlanner(adapter, planner_factory=lambda robot: _FakeCuroboPlanner())
    state = adapter.get_robot_state()
    target = state.end_effector_poses["primary"]
    failed = planner.solve_ik(target, state, arm="primary")
    assert not failed.ok and failed.error.code.value == "ik_failed"
    unknown = planner.solve_ik(target, state, arm="third")
    assert not unknown.ok and unknown.error.code.value == "not_found"
    wrong_frame = Pose(
        position=np.zeros(3), quaternion_wxyz=np.array((1.0, 0.0, 0.0, 0.0)), frame="other"
    )
    mismatch = planner.solve_ik(wrong_frame, state, arm="primary")
    assert not mismatch.ok and mismatch.error.code.value == "invalid_request"


def test_planner_plan_to_pose_resamples_to_control_period() -> None:
    from cap_harness.robodojo.planning import RoboDojoPlanner

    adapter, _env = _restarted_adapter()
    ramp = np.linspace(0.0, 0.5, 51)[:, None].repeat(6, axis=1)
    fake = _FakeCuroboPlanner(paths=[ramp])
    planner = RoboDojoPlanner(adapter, planner_factory=lambda robot: fake)
    state = adapter.get_robot_state()
    target = state.end_effector_poses["secondary"]
    result = planner.plan_to_pose(state, target, arm="secondary")
    assert result.ok, result.error
    trajectory = result.trajectory
    assert trajectory is not None
    assert trajectory.dt_s == pytest.approx(adapter.control_period_s)
    assert trajectory.joint_positions.shape == (6, 6)
    np.testing.assert_allclose(trajectory.joint_positions[-1], ramp[-1])
    assert trajectory.planner == "curobo_robodojo_pose"
    assert trajectory.expected_start is state
    assert trajectory.gripper_positions.shape == (6,)


def test_planner_plan_to_joints_uses_cspace_trajectory() -> None:
    from cap_harness.robodojo.planning import RoboDojoPlanner

    adapter, _env = _restarted_adapter()
    joint_path = np.linspace(0.0, 1.0, 101)[:, None].repeat(6, axis=1)
    fake = _FakeCuroboPlanner(joint_paths=[joint_path])
    planner = RoboDojoPlanner(adapter, planner_factory=lambda robot: fake)
    state = adapter.get_robot_state()
    result = planner.plan_to_joints(state, np.full(6, 0.9), arm="primary")
    assert result.ok, result.error
    assert result.trajectory is not None
    assert result.trajectory.joint_positions.shape == (11, 6)  # 0.4 s at 25 Hz
    assert fake.calls == ["joint"]
    bad = planner.plan_to_joints(state, np.zeros(5), arm="primary")
    assert not bad.ok and bad.error.code.value == "invalid_request"


def test_planner_plan_synchronized_motion_pads_shorter_arm() -> None:
    from cap_harness.robodojo.planning import RoboDojoPlanner

    adapter, _env = _restarted_adapter()
    short = np.linspace(0.0, 0.2, 51)[:, None].repeat(6, axis=1)  # 0.2 s -> 6 ticks
    long = np.linspace(0.0, 0.4, 101)[:, None].repeat(6, axis=1)  # 0.4 s -> 11 ticks
    fake = _FakeCuroboPlanner(paths=[short, long])
    planner = RoboDojoPlanner(adapter, planner_factory=lambda robot: fake)
    state = adapter.get_robot_state()
    targets = {
        "primary": state.end_effector_poses["primary"],
        "secondary": state.end_effector_poses["secondary"],
    }
    result = planner.plan_synchronized_motion(state, targets)
    assert result.ok, result.error
    trajectory = result.trajectory
    assert trajectory is not None
    assert trajectory.waypoint_count == 11
    np.testing.assert_allclose(trajectory.joint_positions["primary"][-1], short[-1])
    np.testing.assert_allclose(trajectory.joint_positions["secondary"][-1], long[-1])
    assert trajectory.gripper_positions["primary"].shape == (11,)
    missing = planner.plan_synchronized_motion(state, {"primary": targets["primary"]})
    assert not missing.ok and missing.error.code.value == "invalid_request"


def test_planner_requires_a_reset_environment() -> None:
    from cap_harness.robodojo.planning import RoboDojoPlanner

    adapter, _env = _adapter()  # never reset
    planner = RoboDojoPlanner(adapter, planner_factory=lambda robot: _FakeCuroboPlanner())
    result = planner.solve_ik(_home_state().end_effector_poses["primary"], _home_state(), arm="primary")
    assert not result.ok and result.error.code.value == "adapter_failed"


def test_adapter_horizon_truncates_task_step_limit() -> None:
    from cap_harness.robodojo.adapter import RoboDojoAdapter

    env = _FakeRoboDojoEnv()
    env.step_lim = 800
    adapter = RoboDojoAdapter(
        registry=_adapter_registry(),
        env_factory=lambda metadata, seed, env_cfg, app: env,
        horizon=5,
    )
    adapter.reset("stack_bowls", 0)
    assert adapter.step_limit == 5  # min(task step_lim, requested horizon)
    assert adapter.camera_width == 640 and adapter.camera_height == 480

    env2 = _FakeRoboDojoEnv()
    env2.step_lim = 800
    adapter2 = RoboDojoAdapter(
        registry=_adapter_registry(),
        env_factory=lambda metadata, seed, env_cfg, app: env2,
    )
    adapter2.reset("stack_bowls", 0)
    assert adapter2.step_limit == 800


def test_task_switch_invalidates_cached_planner() -> None:
    adapter, _env = _adapter()
    adapter.reset("stack_bowls", 0)
    first = adapter.planner()
    adapter.reset("stack_bowls", 1)  # same task: env reused, planner stays cached
    assert adapter.planner() is first
    adapter.reset("hang_mugs", 0)  # task switch: env rebuilt, planner cache dropped
    assert adapter.planner() is not first
