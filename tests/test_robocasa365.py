from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.contracts import (
    ArmCommand,
    ExecutionResult,
    IKResult,
    Pose,
    RobotAction,
    Trajectory,
)
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.registry import ROBOCASA365_PUBLIC_TOOL_NAMES, ToolRegistry
from cap_harness.robocasa365.adapter import BASE_FRAME, RoboCasa365Adapter
from cap_harness.robocasa365.codec import RoboCasa365ActionCodec
from cap_harness.robocasa365.registry import RoboCasa365RegistryError, RoboCasa365TaskRegistry


class _FakeMjState:
    def __init__(self, qpos: np.ndarray) -> None:
        self._qpos = np.array(qpos, dtype=np.float64, copy=True)

    def flatten(self) -> np.ndarray:
        return np.concatenate([[0.0], self._qpos])


class _FakeSimModel:
    _JOINTS = ("gripper0_right_joint", "robot0/joint_torso_height")

    def __init__(self, camera_names: tuple[str, ...]) -> None:
        self._camera_names = list(camera_names)
        self.stat = SimpleNamespace(extent=2.0)
        self.vis = SimpleNamespace(map=SimpleNamespace(znear=0.01, zfar=50.0))
        self.cam_fovy = [60.0 for _ in self._camera_names]
        self.joint_names = list(self._JOINTS)
        self.jnt_qposadr = np.array([11, 13], dtype=np.int64)
        self.jnt_range = np.array([[-1.0, 1.0], [0.0, 0.34]], dtype=np.float64)
        self._xml = "<fake pandaomron model/>"

    def camera_name2id(self, name: str) -> int:
        return self._camera_names.index(name)

    def joint_name2id(self, name: str) -> int:
        return self.joint_names.index(name)

    def get_xml(self) -> str:
        return self._xml


class _FakeSimData:
    def __init__(self, camera_names: tuple[str, ...]) -> None:
        # qpos layout: 0-10 free, 11/12 gripper, 13 torso height.
        self.qpos = np.zeros(14, dtype=np.float64)
        self.qpos[11] = 0.04
        self.qpos[12] = -0.04
        # Solver starting fields persisted by snapshot schema v2.
        self.ctrl = np.array([0.1, -0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float64)
        self.qacc_warmstart = np.array([0.01, -0.02, 0.03], dtype=np.float64)
        self.base_pos = np.array([-0.5, 0.2, 0.0], dtype=np.float64)
        self.base_yaw = 0.0
        self._cam_names = camera_names

    def _rot(self, yaw: float) -> np.ndarray:
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def get_body_xpos(self, name: str) -> np.ndarray:
        if name == "robot0_link0":
            return self.base_pos + np.array([0.0, 0.0, 0.9], dtype=np.float64)
        return self.base_pos.copy()

    def get_body_xmat(self, name: str) -> np.ndarray:
        del name
        return self._rot(self.base_yaw)

    def get_site_xpos(self, name: str) -> np.ndarray:
        del name
        return self.base_pos + np.array([0.4, 0.0, 1.2], dtype=np.float64)

    def get_site_xmat(self, name: str) -> np.ndarray:
        del name
        return np.diag([1.0, -1.0, -1.0])

    def get_camera_xpos(self, name: str) -> np.ndarray:
        del name
        return self.base_pos + np.array([-0.6, 0.0, 1.4], dtype=np.float64)

    def get_camera_xmat(self, name: str) -> np.ndarray:
        del name
        return np.eye(3, dtype=np.float64)


class _FakeSim:
    def __init__(self, camera_names: tuple[str, ...]) -> None:
        self.model = _FakeSimModel(camera_names)
        self.data = _FakeSimData(camera_names)

    def reset(self) -> None:
        pass

    def forward(self) -> None:
        pass

    def get_state(self) -> _FakeMjState:
        return _FakeMjState(self.data.qpos)

    def set_state_from_flattened(self, value: np.ndarray) -> None:
        flat = np.asarray(value, dtype=np.float64).reshape(-1)
        self.data.qpos[...] = flat[1 : 1 + self.data.qpos.size]


class _FakePandaOmronEnv:
    def __init__(self, camera_names: tuple[str, ...], *, h: int, w: int, lang: str) -> None:
        self.camera_names = camera_names
        self._h = h
        self._w = w
        self.lang = lang
        self.sim = _FakeSim(camera_names)
        self.ep_meta: dict | None = None
        self.reloaded_xml: str | None = None
        self.robots = [
            SimpleNamespace(
                _joint_positions=np.zeros(7, dtype=np.float64),
                _joint_velocities=np.zeros(7, dtype=np.float64),
                _ref_gripper_joint_pos_indexes={"right": [11, 12]},
                gripper={"right": SimpleNamespace(important_sites={"grip_site": "gripper0_right_grip_site"})},
                composite_controller=SimpleNamespace(
                    _action_split_indexes={
                        "right": (0, 7),
                        "right_gripper": (7, 8),
                        "base": (8, 11),
                        "torso": (11, 12),
                    }
                ),
            )
        ]
        self.action_spec = (np.full(13, -1.0), np.full(13, 1.0))
        self.success = False
        self.actions: list[np.ndarray] = []

    # -- robocasa/robosuite API surface used by the snapshot machinery -------
    def get_ep_meta(self) -> dict[str, object]:
        if self.ep_meta is not None:
            return dict(self.ep_meta)
        return {"lang": self.lang}

    def set_ep_meta(self, meta: dict) -> None:
        self.ep_meta = dict(meta)

    def edit_model_xml(self, xml: str) -> str:
        return xml

    def reset_from_xml_string(self, xml: str) -> None:
        self.reloaded_xml = xml

    def update_state(self) -> None:
        pass

    def _get_observations(self, force_update: bool = False) -> dict[str, np.ndarray]:
        del force_update
        return self._obs()

    def _obs(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for cam in self.camera_names:
            out[f"{cam}_image"] = np.zeros((self._h, self._w, 3), dtype=np.uint8)
            out[f"{cam}_depth"] = np.full((self._h, self._w, 1), 0.5, dtype=np.float64)
        return out

    def reset(self) -> dict[str, np.ndarray]:
        return self._obs()

    def step(self, action: np.ndarray):
        self.actions.append(action.copy())
        self.robots[0]._joint_positions = np.clip(
            self.robots[0]._joint_positions + action[:7] * 0.05, -2.5, 2.5
        )
        # Apply base velocity (8:11) in body frame.
        vx, vy, vyaw = action[8:11]
        c, s = np.cos(self.sim.data.base_yaw), np.sin(self.sim.data.base_yaw)
        self.sim.data.base_pos[0] += (c * vx - s * vy) * 0.05
        self.sim.data.base_pos[1] += (s * vx + c * vy) * 0.05
        self.sim.data.base_yaw += float(vyaw) * 0.05
        # Torso slot (11) is an incremental JOINT_POSITION delta (+/- 0.05 m/tick).
        self.sim.data.qpos[13] = float(
            np.clip(self.sim.data.qpos[13] + action[11] * 0.05, 0.0, 0.34)
        )
        return self._obs(), 0.0, False, {}

    def _check_success(self) -> bool:
        return self.success

    def close(self) -> None:
        pass


def _env_factory(fake_envs: list[_FakePandaOmronEnv]):
    def factory(metadata, seed):
        del seed
        env = _FakePandaOmronEnv(
            metadata.camera_names, h=32, w=32, lang=f"lang-{len(fake_envs)}"
        )
        fake_envs.append(env)
        return env

    return factory


def test_robocasa365_registry_resolution() -> None:
    registry = RoboCasa365TaskRegistry()
    assert "atomic_seen" in registry.available_suites
    assert "composite_seen" in registry.available_suites

    meta = registry.resolve("atomic_seen", 16)
    assert meta.environment == "TurnOnMicrowave"
    assert meta.horizon == 300

    meta2 = registry.resolve("atomic_seen:8")
    assert meta2.environment == "PickPlaceCounterToCabinet"
    assert meta2.horizon == 500

    meta3 = registry.resolve("OpenCabinet")
    assert meta3.environment == "OpenCabinet"

    with pytest.raises(RoboCasa365RegistryError):
        registry.resolve("atomic_seen", 999)


def test_robocasa365_codec_encodes_arm_gripper_base_and_torso() -> None:
    codec = RoboCasa365ActionCodec(
        control_frequency=20.0,
        action_spec=(np.full(13, -1.0), np.full(13, 1.0)),
    )
    adapter = RoboCasa365Adapter(
        env_factory=lambda m, seed: _FakePandaOmronEnv(m.camera_names, h=32, w=32, lang="x"),
        camera_height=32,
        camera_width=32,
    )
    obs = adapter.reset(("atomic_seen", 16), seed=1)
    state = obs.robot_state
    act = RobotAction(
        arms={
            "primary": ArmCommand(
                mode="joint_position",
                target=np.full(7, 0.02, dtype=np.float64),
                gripper_position=0.0,
                embodiment="robocasa365",
            )
        }
    )
    vec = codec.encode(act, state, base_velocity=(0.5, -0.25, 0.1), base_mode=1.0, torso_delta=0.4)
    assert vec.shape == (13,)
    assert np.allclose(vec[:7], 0.4)
    assert np.isclose(vec[7], 1.0)  # closed -> native +1.0
    assert np.allclose(vec[8:11], [0.5, -0.25, 0.1])
    assert np.isclose(vec[11], 0.4)  # torso delta passes through its slot
    assert np.isclose(vec[12], 1.0)
    adapter.close()


def test_robocasa365_adapter_lifecycle_and_mobile_navigation() -> None:
    fake_envs: list[_FakePandaOmronEnv] = []
    adapter = RoboCasa365Adapter(
        env_factory=_env_factory(fake_envs), camera_height=64, camera_width=64
    )
    obs = adapter.reset(("atomic_seen", 8), seed=7)
    assert obs.task_context.language == "lang-0"
    assert set(obs.cameras) == {
        "robot0_agentview_center",
        "robot0_agentview_left",
        "robot0_agentview_right",
        "robot0_eye_in_hand",
    }
    assert obs.robot_state.base_frame == BASE_FRAME
    assert adapter.get_base_pose() == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
    assert adapter.success_observed_step is None
    assert adapter.episode_fingerprint is not None
    assert adapter.episode_fingerprint["language"] == "lang-0"

    nav = adapter.navigate_to_pose(0.2, 0.1, 0.15, max_steps=150)
    assert nav.ok
    bx, by, byaw = adapter.get_base_pose()
    assert abs(bx - 0.2) <= 0.04
    assert abs(by - 0.1) <= 0.04
    assert abs(byaw - 0.15) <= 0.08

    state = adapter.get_robot_state()
    traj = Trajectory(
        arm="primary",
        joint_names=state.joint_names["primary"],
        joint_positions=np.vstack([state.joint_positions["primary"], np.full(7, 0.02)]),
        dt_s=adapter.control_period_s,
        expected_start=state,
        planner="interpolation",
        collision_aware=False,
        embodiment="robocasa365",
    )
    exec_res = adapter.execute_trajectory(traj)
    assert exec_res.ok

    bad_grip = adapter.set_gripper(2.0)
    assert not bad_grip.ok and bad_grip.error and bad_grip.error.code == ErrorCode.INVALID_REQUEST

    pose, ik_state = adapter.ik_request(Pose((0.4, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0), BASE_FRAME), state, "primary")
    assert pose.frame == BASE_FRAME
    assert ik_state is state

    reg = ToolRegistry(public_extension_allowlist=ROBOCASA365_PUBLIC_TOOL_NAMES)
    assert "robocasa365.navigate_to_pose" in ROBOCASA365_PUBLIC_TOOL_NAMES
    assert "robocasa365.move_torso" in ROBOCASA365_PUBLIC_TOOL_NAMES
    assert "robocasa365.reset_torso" in ROBOCASA365_PUBLIC_TOOL_NAMES
    adapter.close()


def test_robocasa365_episode_budget_reads_constructor_max_steps() -> None:
    """The 1000-step comparison protocol is a constructor value, not a constant.

    ``run_program`` resolves ``--max-steps`` (or the stated horizon) and passes
    it as ``horizon``; every remaining-budget check must scale with it. This
    pins the fail-fast path added with the execution speedups: a trajectory
    that cannot fit in ``horizon - elapsed`` burns zero simulator ticks.
    """
    envs: list[_FakePandaOmronEnv] = []
    adapter = RoboCasa365Adapter(
        env_factory=_env_factory(envs),
        camera_height=32,
        camera_width=32,
        horizon=1000,
    )
    adapter.reset(("atomic_seen", 8), seed=7)
    assert adapter.horizon == 1000

    state = adapter.get_robot_state()
    start = np.array(state.joint_positions["primary"], dtype=np.float64)
    positions = np.vstack([start + 0.001 * index for index in range(30)])
    traj = Trajectory(
        arm="primary",
        joint_names=state.joint_names["primary"],
        joint_positions=positions,
        dt_s=adapter.control_period_s,
        expected_start=state,
        planner="interpolation",
        collision_aware=False,
        embodiment="robocasa365",
    )
    adapter._elapsed_steps = 990
    result = adapter.execute_trajectory(traj)
    assert not result.ok
    assert result.error is not None and result.error.code == ErrorCode.INVALID_REQUEST
    assert result.error.details["remaining"] == 10
    assert result.error.details["waypoints"] > 10
    assert result.steps_executed == 0
    assert envs[0].actions == []
    adapter.close()


def test_robocasa365_saved_snapshot_pins_episode_across_adapters(tmp_path: Path) -> None:
    cache = tmp_path / "episodes"
    first_envs: list[_FakePandaOmronEnv] = []
    adapter_a = RoboCasa365Adapter(
        env_factory=_env_factory(first_envs),
        camera_height=32,
        camera_width=32,
        init_mode="saved",
        episode_cache_dir=cache,
    )
    obs_a = adapter_a.reset(("atomic_seen", 8), seed=7)
    fp_a = dict(adapter_a.episode_fingerprint)
    assert fp_a["language"] == "lang-0"
    adapter_a.close()
    snapshot = cache / "default" / "atomic_seen" / "task_08" / "seed_00007.npz"
    assert snapshot.is_file()

    # A second adapter builds a fresh env (whose own language would differ) and
    # must instead restore the persisted episode bit-for-bit.
    second_envs: list[_FakePandaOmronEnv] = []
    adapter_b = RoboCasa365Adapter(
        env_factory=_env_factory(second_envs),
        camera_height=32,
        camera_width=32,
        init_mode="saved",
        episode_cache_dir=cache,
    )
    obs_b = adapter_b.reset(("atomic_seen", 8), seed=7)
    fp_b = dict(adapter_b.episode_fingerprint)
    assert fp_b == fp_a
    assert obs_b.task_context.language == "lang-0"  # from the snapshot, not the new env
    assert second_envs[0].reloaded_xml is not None  # model was reloaded from the saved xml
    assert np.allclose(
        np.asarray(second_envs[0].sim.data.qpos),
        np.asarray(first_envs[0].sim.data.qpos),
    )
    # Without a cache dir the adapter still fingerprints but never restores.
    third_envs: list[_FakePandaOmronEnv] = []
    adapter_c = RoboCasa365Adapter(
        env_factory=_env_factory(third_envs),
        camera_height=32,
        camera_width=32,
        init_mode="saved",
    )
    obs_c = adapter_c.reset(("atomic_seen", 8), seed=7)
    assert obs_c.task_context.language == "lang-0"  # fresh env language by index
    adapter_b.close()
    adapter_c.close()


def test_robocasa365_snapshot_cache_key_includes_split(tmp_path: Path) -> None:
    cache = tmp_path / "episodes"
    adapter = RoboCasa365Adapter(
        env_factory=lambda m, s: _FakePandaOmronEnv(m.camera_names, h=32, w=32, lang="x"),
        camera_height=32,
        camera_width=32,
        init_mode="saved",
        episode_cache_dir=cache,
        split="target",
    )
    adapter.reset(("atomic_seen", 4), seed=1)
    adapter.close()
    assert (cache / "target" / "atomic_seen" / "task_04" / "seed_00001.npz").is_file()

    with pytest.raises(ValueError):
        RoboCasa365Adapter(split="nope")


def test_robocasa365_split_follows_create_env_semantics() -> None:
    # create_env(split=...) semantics: "target" -> target object instances over
    # the ten (layout, style) target pairs; "pretrain" -> pretrain instances over
    # layout_ids/style_ids -2; unset -> the constructor's obj_instance_split.
    for split, want_obj in (("target", "target"), ("pretrain", "pretrain")):
        adapter = RoboCasa365Adapter(
            env_factory=lambda m, s: _FakePandaOmronEnv(m.camera_names, h=32, w=32, lang="x"),
            camera_height=32,
            camera_width=32,
            split=split,
        )
        adapter.reset(("atomic_seen", 4), seed=1)
        assert adapter._resolved_obj_instance_split() == want_obj
        adapter.close()

    plain = RoboCasa365Adapter(
        env_factory=lambda m, s: _FakePandaOmronEnv(m.camera_names, h=32, w=32, lang="x"),
        camera_height=32,
        camera_width=32,
        obj_instance_split=None,
    )
    plain.reset(("atomic_seen", 4), seed=1)
    assert plain._resolved_obj_instance_split() is None
    plain.close()


def test_robocasa365_success_observed_step_latches_without_early_stop() -> None:
    fake_envs: list[_FakePandaOmronEnv] = []
    adapter = RoboCasa365Adapter(
        env_factory=_env_factory(fake_envs), camera_height=32, camera_width=32
    )
    adapter.reset(("atomic_seen", 8), seed=3)
    env = fake_envs[0]
    hold = RobotAction(
        {
            "primary": ArmCommand(
                "joint_position",
                np.zeros(7),
                0.5,
                embodiment="robocasa365",
            )
        }
    )

    env.success = True
    first = adapter.step(hold)
    assert adapter.success_observed_step == 1
    assert first.terminated is False  # no early termination
    assert first.truncated is False

    env.success = False  # leave the goal state again
    adapter.step(hold)
    adapter.step(hold)
    assert adapter.success_observed_step == 1  # latched at the first satisfied step

    # A new episode clears the latch.
    adapter.reset(("atomic_seen", 8), seed=4)
    assert adapter.success_observed_step is None
    adapter.close()


def test_robocasa365_move_torso_servo_and_reset() -> None:
    fake_envs: list[_FakePandaOmronEnv] = []
    adapter = RoboCasa365Adapter(
        env_factory=_env_factory(fake_envs), camera_height=32, camera_width=32
    )
    adapter.reset(("atomic_seen", 8), seed=5)
    meta = dict(adapter.get_controller_metadata())
    assert meta["torso"]["height_range_m"] == [0.0, 0.34]

    up = adapter.move_torso(0.30)
    assert up.ok
    assert abs(fake_envs[0].sim.data.qpos[13] - 0.30) <= 0.005

    back = adapter.reset_torso()
    assert back.ok
    assert fake_envs[0].sim.data.qpos[13] <= 0.005

    rejected = adapter.move_torso(1.5)
    assert not rejected.ok and rejected.error and rejected.error.code == ErrorCode.INVALID_REQUEST
    adapter.close()


def test_robocasa365_snapshot_schema_v2_and_v1_rejection(tmp_path: Path) -> None:
    cache = tmp_path / "episodes"
    first_envs: list[_FakePandaOmronEnv] = []
    adapter = RoboCasa365Adapter(
        env_factory=_env_factory(first_envs),
        camera_height=32,
        camera_width=32,
        init_mode="saved",
        episode_cache_dir=cache,
    )
    adapter.reset(("atomic_seen", 8), seed=9)
    adapter.close()
    snapshot = cache / "default" / "atomic_seen" / "task_08" / "seed_00009.npz"
    with np.load(snapshot) as data:
        assert int(data["schema_version"]) == 2
        assert "ctrl" in data and "qacc_warmstart" in data
        stored_ctrl = np.asarray(data["ctrl"], dtype=np.float64)
        stored_warmstart = np.asarray(data["qacc_warmstart"], dtype=np.float64)

    # Restore must re-apply the solver starting fields the snapshot persisted.
    second_envs: list[_FakePandaOmronEnv] = []
    adapter_restore = RoboCasa365Adapter(
        env_factory=_env_factory(second_envs),
        camera_height=32,
        camera_width=32,
        init_mode="saved",
        episode_cache_dir=cache,
    )
    adapter_restore.reset(("atomic_seen", 8), seed=9)
    assert np.allclose(np.asarray(second_envs[0].sim.data.ctrl), stored_ctrl)
    assert np.allclose(np.asarray(second_envs[0].sim.data.qacc_warmstart), stored_warmstart)
    adapter_restore.close()

    # A v1 snapshot (wrong effective chassis mass) must be refused explicitly.
    stale = cache / "default" / "atomic_seen" / "task_08" / "seed_00010.npz"
    np.savez_compressed(stale, schema_version=np.int64(1))
    third_envs: list[_FakePandaOmronEnv] = []
    adapter_v1 = RoboCasa365Adapter(
        env_factory=_env_factory(third_envs),
        camera_height=32,
        camera_width=32,
        init_mode="saved",
        episode_cache_dir=cache,
    )
    with pytest.raises(RuntimeError, match="schema 1"):
        adapter_v1.reset(("atomic_seen", 8), seed=10)
    adapter_v1.close()


def test_cli_exposes_split_and_episode_cache() -> None:
    from pathlib import Path as _Path

    from cap_harness.cli import build_parser
    from cap_harness.run import DEFAULT_ROBOCASA365_EPISODE_CACHE

    assert DEFAULT_ROBOCASA365_EPISODE_CACHE == _Path("outputs/episode-cache/robocasa365")
    parser = build_parser()

    run_args = parser.parse_args(
        [
            "run",
            "--benchmark",
            "robocasa365",
            "--suite",
            "atomic_seen",
            "--task-id",
            "4",
            "--seed",
            "51",
            "--program",
            "p.py",
            "--split",
            "pretrain",
            "--episode-cache",
            "/tmp/ep-cache",
        ]
    )
    assert run_args.split == "pretrain"
    assert run_args.episode_cache == _Path("/tmp/ep-cache")
    assert run_args.init_mode == "saved"

    batch_args = parser.parse_args(
        [
            "run-batch",
            "--benchmark",
            "robocasa365",
            "--suite",
            "atomic_seen",
            "--task-id",
            "4",
            "--seeds",
            "51",
            "--program",
            "p.py",
            "--split",
            "target",
        ]
    )
    assert batch_args.split == "target"
    assert batch_args.episode_cache is None  # run_program supplies the robocasa365 default

    defaults = parser.parse_args(
        [
            "run",
            "--benchmark",
            "robocasa365",
            "--suite",
            "atomic_seen",
            "--task-id",
            "4",
            "--seed",
            "51",
            "--program",
            "p.py",
        ]
    )
    assert defaults.split is None and defaults.episode_cache is None

    import pytest as _pytest

    with _pytest.raises(SystemExit):
        parser.parse_args(
            [
                "run",
                "--benchmark",
                "robocasa365",
                "--suite",
                "atomic_seen",
                "--task-id",
                "4",
                "--seed",
                "51",
                "--program",
                "p.py",
                "--split",
                "bogus",
            ]
        )


def _reach_stub_api(adapter, *, reach_x=0.55, reach_z=10.0, move_impl=None):
    from cap_harness.api import CapApi

    class _StubApi(CapApi):
        def __init__(self, adapter):
            super().__init__(adapter)
            self.moved_poses = []
            self.base_calls = 0
            self.torso_calls = 0

        def _approach_corridor_limit(self, direction_odom):
            # Unit tests isolate the corridor math (tested separately).
            return None

        def solve_ik(self, target_pose, seed_joints=None, *, arm="primary", backend=None):
            reachable = (
                float(target_pose.position[0]) <= reach_x
                and float(target_pose.position[2]) <= reach_z
            )
            return IKResult(
                ok=reachable,
                arm=arm,
                embodiment="robocasa365",
                joint_positions=np.zeros(7) if reachable else None,
                error=None if reachable else ApiError(ErrorCode.PLANNING_FAILED, "out of reach"),
            )

        def move_to_pose(self, target_pose, tolerance=0.01, max_steps=120, *, arm="primary", strategy=None):
            pose = target_pose if isinstance(target_pose, Pose) else None
            assert pose is not None
            self.moved_poses.append(pose)
            if move_impl is not None:
                return move_impl(self, pose, tolerance, max_steps, arm, strategy)
            ok = (
                float(pose.position[0]) <= reach_x
                and float(pose.position[2]) <= reach_z
            )
            return ExecutionResult(
                ok=ok,
                steps_executed=10 if ok else 0,
                error=None if ok else ApiError(ErrorCode.PLANNING_FAILED, "out of reach"),
                final_errors={"position_m": 0.005} if ok else {},
            )

    return _StubApi(adapter)


def test_approach_to_reach_arm_only_fast_path() -> None:
    fake_envs: list[_FakePandaOmronEnv] = []
    adapter = RoboCasa365Adapter(env_factory=_env_factory(fake_envs), camera_height=32, camera_width=32)
    adapter.reset(("atomic_seen", 8), seed=21)
    api = _reach_stub_api(adapter)
    result = api.approach_to_reach(Pose((0.40, 0.0, 0.30), (1.0, 0.0, 0.0, 0.0), BASE_FRAME))
    assert result.ok
    assert result.diagnostics["strategy"] == "arm"
    # Episode-start odom: the base has not moved.
    assert adapter.get_base_pose()[:2] == pytest.approx((0.0, 0.0), abs=1e-6)
    adapter.close()


def test_approach_to_reach_coordinates_base_and_reprojects_target() -> None:
    fake_envs: list[_FakePandaOmronEnv] = []
    adapter = RoboCasa365Adapter(env_factory=_env_factory(fake_envs), camera_height=32, camera_width=32)
    adapter.reset(("atomic_seen", 8), seed=22)
    api = _reach_stub_api(adapter, reach_x=0.55)
    result = api.approach_to_reach(Pose((0.70, 0.0, 0.30), (1.0, 0.0, 0.0, 0.0), BASE_FRAME))
    assert result.ok
    assert result.diagnostics["strategy"] == "base_torso_arm"
    base_x, base_y, _ = adapter.get_base_pose()
    assert base_x > 0.1  # base advanced toward the target
    # The decisive evidence of frame re-projection: the final move targets the
    # SAME world point, which is now closer in the moved base frame (<0.55).
    final_pose = api.moved_poses[-1]
    assert float(final_pose.position[0]) < 0.55
    assert result.steps_executed > 0
    adapter.close()


def test_approach_to_reach_lifts_torso_when_height_is_out_of_reach() -> None:
    fake_envs: list[_FakePandaOmronEnv] = []
    adapter = RoboCasa365Adapter(env_factory=_env_factory(fake_envs), camera_height=32, camera_width=32)
    adapter.reset(("atomic_seen", 8), seed=23)
    api = _reach_stub_api(adapter, reach_x=0.55, reach_z=0.50)
    result = api.approach_to_reach(Pose((0.40, 0.0, 0.75), (1.0, 0.0, 0.0, 0.0), BASE_FRAME))
    assert result.ok
    assert result.diagnostics["strategy"] == "base_torso_arm"
    assert result.diagnostics["torso_after"] > result.diagnostics["torso_before"] + 0.1
    adapter.close()


def test_approach_to_reach_is_registered_only_under_the_robocasa_allowlist() -> None:
    fake_envs: list[_FakePandaOmronEnv] = []
    adapter = RoboCasa365Adapter(env_factory=_env_factory(fake_envs), camera_height=32, camera_width=32)
    adapter.reset(("atomic_seen", 8), seed=24)
    api = _reach_stub_api(adapter)

    registry = api.register_tools(
        ToolRegistry(public_extension_allowlist=ROBOCASA365_PUBLIC_TOOL_NAMES)
    )
    assert registry.get("robocasa365.approach_to_reach") is not None
    assert "robocasa365.approach_to_reach" in ROBOCASA365_PUBLIC_TOOL_NAMES

    with pytest.raises(ValueError, match="unallowlisted"):
        api.register_tools(
            ToolRegistry(
                public_extension_allowlist=frozenset(
                    name
                    for name in ROBOCASA365_PUBLIC_TOOL_NAMES
                    if name != "robocasa365.approach_to_reach"
                )
            )
        )
    adapter.close()


def test_approach_to_reach_rejects_embodiment_without_platform_tools() -> None:
    from cap_harness.api import CapApi

    class _BareAdapter:
        embodiment = "robocasa365"

        def get_robot_state(self):
            raise RuntimeError("not reset")

    result = CapApi(_BareAdapter()).approach_to_reach(
        Pose((0.4, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0), BASE_FRAME)
    )
    assert not result.ok
    assert result.error is not None and result.error.code == ErrorCode.UNSUPPORTED


def test_corridor_forward_limit_uses_observed_points() -> None:
    from cap_harness.api import CapApi

    # robot0_base sits on the arm pedestal: floor-level obstacles are at about
    # -platform_height, so the band is given relative to the frame origin.
    z_low, z_high = -1.0, -0.45
    points = np.array(
        [
            [0.90, 0.10, -0.80],  # nearest chassis-band obstacle -> limit 0.30
            [1.20, 0.40, -0.80],  # outside the half-width
            [0.50, 0.00, -0.80],  # before the corridor starts
            [1.00, 0.00, 0.10],   # countertop height: above the chassis band
            [1.00, 0.00, -1.20],  # below the floor band
        ],
        dtype=np.float64,
    )
    assert CapApi._corridor_forward_limit(points, (1.0, 0.0), z_low, z_high) == pytest.approx(0.30)
    outside = points[[1, 2, 3, 4]]
    assert CapApi._corridor_forward_limit(outside, (1.0, 0.0), z_low, z_high) is None
    assert CapApi._corridor_forward_limit(np.empty((0, 3)), (1.0, 0.0), z_low, z_high) is None
    # The fake platform rides 0.9 m above its support, which is the offset the
    # primitive derives its band from.
    fake_envs: list[_FakePandaOmronEnv] = []
    adapter = RoboCasa365Adapter(env_factory=_env_factory(fake_envs), camera_height=32, camera_width=32)
    adapter.reset(("atomic_seen", 8), seed=27)
    assert adapter.platform_height == pytest.approx(0.9, abs=1e-6)
    adapter.close()


def test_approach_to_reach_lowers_torso_between_candidates() -> None:
    fake_envs: list[_FakePandaOmronEnv] = []
    adapter = RoboCasa365Adapter(env_factory=_env_factory(fake_envs), camera_height=32, camera_width=32)
    adapter.reset(("atomic_seen", 8), seed=25)

    def move_impl(api_self, pose, tolerance, max_steps, arm, strategy):
        base_x = adapter.get_base_pose()[0]
        torso = adapter.torso_height or 0.0
        ok = base_x >= 0.15 and torso <= 1e-6
        return ExecutionResult(
            ok=ok,
            steps_executed=10 if ok else 0,
            error=None if ok else ApiError(ErrorCode.PLANNING_FAILED, "out of reach"),
            final_errors={"position_m": 0.005} if ok else {},
        )

    api = _reach_stub_api(adapter, reach_x=0.65, move_impl=move_impl)
    result = api.approach_to_reach(Pose((0.70, 0.0, 0.30), (1.0, 0.0, 0.0, 0.0), BASE_FRAME))
    assert result.ok
    assert result.diagnostics["strategy"] == "base_torso_arm"
    # The column was raised by an early candidate and the winning candidate had
    # to bring it back down to the entry height.
    assert result.diagnostics["torso_after"] == pytest.approx(0.0, abs=1e-6)
    coordinate_attempts = [a for a in result.diagnostics["attempts"] if a.get("phase") == "coordinate"]
    lifted = [a for a in coordinate_attempts if float(a.get("torso_target_m", 0)) > 0.1]
    assert lifted, "expected a candidate that raises the torso"
    assert any(
        float(a.get("torso_target_m", 1)) <= 1e-9 and a.get("torso_move_ok") is True
        for a in coordinate_attempts
    )
    adapter.close()


def test_approach_to_reach_retracts_after_start_self_collision() -> None:
    fake_envs: list[_FakePandaOmronEnv] = []
    adapter = RoboCasa365Adapter(env_factory=_env_factory(fake_envs), camera_height=32, camera_width=32)
    adapter.reset(("atomic_seen", 8), seed=26)
    calls = {"n": 0}

    def move_impl(api_self, pose, tolerance, max_steps, arm, strategy):
        if calls["n"] == 0:
            calls["n"] += 1
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(
                    ErrorCode.PLANNING_FAILED,
                    "cuRobo start state infeasible (self_collision)",
                    details={"failure_kind": "start_self_collision"},
                ),
            )
        calls["n"] += 1
        return ExecutionResult(ok=True, steps_executed=10, final_errors={"position_m": 0.004})

    api = _reach_stub_api(adapter, move_impl=move_impl)
    target = Pose((0.40, 0.0, 0.30), (1.0, 0.0, 0.0, 0.0), BASE_FRAME)
    result = api.approach_to_reach(target)
    assert result.ok
    assert result.diagnostics["strategy"] == "arm_after_retract"
    # First call was the target, second the small upward retract.
    assert len(api.moved_poses) >= 2
    assert float(api.moved_poses[1].position[2]) == pytest.approx(0.34, abs=1e-6)
    adapter.close()

