"""Unit tests for the S2 tabletop benchmark adapter (scene_v6c / iw006).

These run in the tabletop venv (mujoco 3.16 + mink); the simulator checkout and GPU
rendering are required for the adapter tests, so they are skipped when unavailable.

    third_party/Fenglong_EdenSim/.venv-tabletop/bin/python -m pytest tests/test_tabletop_s2.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

# MuJoCo binds its GL backend at first import; set the backend before anything imports it.
os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[1]
CLONE = ROOT / "third_party" / "Fenglong_EdenSim"

pytestmark = pytest.mark.skipif(
    not (CLONE / "tabletop_s2" / "scene" / "station.xml").is_file(),
    reason="Fenglong_EdenSim tabletop_s2 checkout is missing",
)

_MUJOCO = importlib.util.find_spec("mujoco") is not None
MINK = importlib.util.find_spec("mink") is not None

from cap_harness.contracts import ArmCommand, RobotAction  # noqa: E402
from cap_harness.tabletop_s2 import (  # noqa: E402
    TabletopS2Adapter,
    TabletopS2TaskRegistry,
)
from cap_harness.tabletop_s2.codec import JAW_STROKE_M, LEFT_JOINT_NAMES  # noqa: E402


def test_registry_resolves_suites():
    registry = TabletopS2TaskRegistry()
    assert registry.suites() == (
        "front45_20",
        "development",
        "fresh100",
        "fixed_robot_v7_12",
        "fixed_robot_v7_success4",
    )
    metadata = registry.resolve("front45_20", 0)
    assert metadata.suite_name == "front45_20"
    assert metadata.task_id == 0
    assert metadata.arms == ("primary",)
    assert metadata.camera_names == ("s2_head_rgbd", "s2_wrist_d405")
    assert int(metadata.case["id"]) == 0
    assert metadata.fixed_base is False
    fixed = registry.resolve("fixed_robot_v7_12", 0)
    assert fixed.fixed_base is True
    assert fixed.manifest_meta.get("fixed_base") is True
    success = registry.resolve("fixed_robot_v7_success4", 0)
    assert success.fixed_base is True
    assert len(success.case["verified_run_metrics"]) > 0
    with pytest.raises(ValueError):
        registry.resolve("front45_20", 999)
    with pytest.raises(ValueError):
        registry.resolve("nope", 0)


@pytest.mark.skipif(not _MUJOCO, reason="mujoco is not installed")
def test_codec_maps_joints_and_gripper():
    import mujoco

    from cap_harness.tabletop_s2.codec import TabletopS2Codec

    class _Plant:
        def __init__(self, model):
            self.model = model
            self.data = mujoco.MjData(model)
            self.commands = []

        def set_controls(self, act, value):
            self.commands.append((int(act), float(value)))

    model = mujoco.MjModel.from_xml_path(str(CLONE / "tabletop_s2" / "scene" / "station.xml"))
    plant = _Plant(model)
    codec = TabletopS2Codec(plant)
    codec.apply(np.zeros(7), 1.0)  # 1.0 = open -> piston 0.0 m
    assert len(plant.commands) == 8  # 7 joints + piston
    jaw_act = int(model.actuator("pneumatic_drive").id)
    assert plant.commands[-1] == (jaw_act, 0.0)
    codec.apply(np.zeros(7), 0.0)  # 0.0 = closed -> piston 0.012 m
    assert plant.commands[-1] == (jaw_act, JAW_STROKE_M)
    for name in LEFT_JOINT_NAMES:
        assert model.actuator(f"s2_{name}").id >= 0


@pytest.mark.skipif(not (_MUJOCO and MINK), reason="mujoco/mink are not installed")
def test_kinematics_freezes_non_arm_joints():
    import mujoco

    from cap_harness.tabletop_s2.kinematics import TabletopS2Kinematics

    model = mujoco.MjModel.from_xml_path(str(CLONE / "tabletop_s2" / "scene" / "station.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("installed").id)
    mujoco.mj_forward(model, data)
    seed = data.qpos.copy()
    kin = TabletopS2Kinematics(model)
    target = kin.tcp_pose(seed)
    position = target[:3, 3] + np.array([0.0, 0.0, 0.05])
    outcome = kin.solve(position, target[:3, :3], seed_qpos=seed, max_iters=600)
    assert outcome.ok, (outcome.position_error_m, outcome.rotation_error_rad)
    # The solved arm joints must reproduce the target...
    full = seed.copy()
    for name, value in zip(LEFT_JOINT_NAMES, outcome.joint_positions):
        full[model.joint(name).qposadr[0]] = value
    fk = kin.tcp_pose(full)
    assert np.linalg.norm(fk[:3, 3] - position) < 5e-3
    # ...and every other joint must stay exactly where the seed left it.
    mask = np.ones(model.nq, bool)
    for name in LEFT_JOINT_NAMES:
        mask[model.joint(name).qposadr[0]] = False
    assert np.max(np.abs(full[mask] - seed[mask])) < 1e-9


@pytest.mark.skipif(not _MUJOCO, reason="mujoco is not installed")
def test_transit_checks_the_swept_payload():
    import mujoco

    from examples.tabletop_s2.transit_planner import JOINTS_10, TransitPlanner

    branches = "".join(
        f'<body pos="0 0 {-i}"><joint name="{name}" type="slide" range="-1 1"/>'
        '<geom size=".01" contype="0" conaffinity="0"/></body>'
        for i, name in enumerate(JOINTS_10[1:], start=1)
    )
    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <worldbody>
            <body name="s2_tcp">
              <joint name="{JOINTS_10[0]}" type="slide" axis="1 0 0" range="-1 1"/>
              <geom size=".01" contype="0" conaffinity="0"/>
              <site name="pneumatic_grasp_tcp"/>
            </body>
            {branches}
            <body name="workpiece" pos="0 .2 0">
              <freejoint name="workpiece_free"/>
              <geom size=".05"/>
            </body>
            <geom name="fixture" pos=".5 .2 0" size=".05"/>
          </worldbody>
        </mujoco>
    """)
    planner = TransitPlanner(model)
    start = np.zeros(10)
    shifted = start.copy()
    shifted[0] = 0.5
    assert not planner.collides(start, model.qpos0, holding=True)
    assert not planner.collides(shifted, model.qpos0, holding=False)
    assert planner.collides(shifted, model.qpos0, holding=True)


@pytest.mark.skipif(not (_MUJOCO and MINK), reason="mujoco/mink are not installed")
def test_check_success_pipeline_mechanical():
    """Harness-wiring test: place the casting at both seats world-side and expect success.

    This validates the adapter's policy-free scoring path (rotary latch from audit samples,
    spindle at-rest check) end to end; it does not exercise a policy motion.
    """
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    registry = TabletopS2TaskRegistry()
    metadata = registry.resolve("front45_20", 0)
    adapter = TabletopS2Adapter(registry=registry, sensors="ideal", replicate=0)
    try:
        adapter.reset(metadata, 0)
        plant = adapter.native_env
        model = plant.model
        data = plant.data
        seats = adapter._seats
        address = model.joint("workpiece_free").qposadr[0]
        dof = model.joint("workpiece_free").dofadr[0]

        def put(transform):
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, np.asarray(transform[:3, :3], float).ravel())
            data.qpos[address:address + 3] = transform[:3, 3]
            data.qpos[address + 3:address + 7] = quat
            data.qvel[dof:dof + 6] = 0.0

        put(np.asarray(seats["rotary"].pose, float))
        adapter._advance(75)
        assert adapter._rotary_ok, adapter.success_diagnostics
        put(np.asarray(seats["spindle"].pose, float))
        adapter._advance(75)
        assert adapter.check_success(), adapter.success_diagnostics
    finally:
        adapter.close()


@pytest.mark.skipif(not (_MUJOCO and MINK), reason="mujoco/mink are not installed")
def test_adapter_reset_observation_and_step():
    os.environ.setdefault("MUJOCO_GL", "egl")
    registry = TabletopS2TaskRegistry()
    metadata = registry.resolve("front45_20", 0)
    adapter = TabletopS2Adapter(registry=registry, sensors="ideal", replicate=0)
    try:
        observation = adapter.reset(metadata, 0)
        assert set(observation.cameras) == {"s2_head_rgbd", "s2_wrist_d405"}
        head = observation.cameras["s2_head_rgbd"]
        assert head.rgb.shape == (576, 960, 3)
        assert head.depth_m.shape == (576, 960)
        assert head.intrinsics.shape == (3, 3)
        state = observation.robot_state
        assert state.embodiment == "tabletop_s2"
        assert np.asarray(state.joint_positions["primary"]).shape == (7,)
        assert 0.0 <= float(state.gripper_positions["primary"]) <= 1.0
        action = RobotAction(
            arms={
                "primary": ArmCommand(
                    mode="joint_position",
                    target=np.asarray(state.joint_positions["primary"]),
                    embodiment="tabletop_s2",
                )
            }
        )
        result = adapter.step(action)
        assert result.ok and result.observation is not None
        assert adapter.check_success() is False  # nothing was attempted
        assert adapter.success_diagnostics["rotary"] is False
    finally:
        adapter.close()
