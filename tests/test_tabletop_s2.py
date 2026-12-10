"""Unit tests for the S2 tabletop benchmark adapter (scene_v6c / iw006).

These run in the tabletop venv (mujoco 3.16 + mink); the simulator checkout and GPU
rendering are required for the adapter tests, so they are skipped when unavailable.

    third_party/Fenglong_EdenSim/.venv-tabletop/bin/python -m pytest tests/test_tabletop_s2.py
"""

from __future__ import annotations

import importlib.util
import json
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
        "dev12",
        "dev_smoke_4",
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
    dev = registry.resolve("dev_smoke_4", 0)
    assert dev.fixed_base is True
    assert dev.manifest_meta.get("fixed_base") is True
    assert len(registry.resolve("dev12", 11).case["layout"]["stations"]) == 2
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

    from cap_harness.tabletop_s2.transit_planner import JOINTS_10, TransitPlanner

    branches = "".join(
        f'<body pos="0 0 {-i}"><joint name="{name}" type="slide" range="-1 1"/>'
        '<geom size=".01" contype="0" conaffinity="0"/></body>'
        for i, name in enumerate(JOINTS_10[2:], start=2)
    )
    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <worldbody>
            <body name="s2_tcp">
              <joint name="{JOINTS_10[0]}" type="slide" axis="1 0 0" range="-1 1"/>
              <joint name="{JOINTS_10[1]}" type="hinge" axis="0 0 1" range="-2 2"/>
              <geom size=".01" contype="0" conaffinity="0"/>
              <site name="pneumatic_grasp_tcp"/>
            </body>
            {branches}
            <body name="workpiece" pos="0 .2 0">
              <freejoint name="workpiece_free"/>
              <geom size=".05"/>
            </body>
            <geom name="fixture" pos=".5 .2 0" size=".05"/>
            <geom name="rotation_fixture" pos="-.2 0 0" size=".05"/>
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
    rotated = start.copy()
    rotated[1] = np.pi / 2
    assert not planner.collides(rotated, model.qpos0, holding=False)
    assert planner.collides(rotated, model.qpos0, holding=True)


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
def test_fixed_base_observations_are_not_privileged():
    """Anti-leak contract: public observations carry no simulator ground truth."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    registry = TabletopS2TaskRegistry()
    metadata = registry.resolve("fixed_robot_v7_success4", 0)
    adapter = TabletopS2Adapter(registry=registry, sensors="ideal", replicate=0)
    try:
        adapter.reset(metadata, 0)
        from cap_harness.api import CapApi
        from cap_harness.registry import TABLETOP_S2_PUBLIC_TOOL_NAMES, ToolRegistry
        from cap_harness.runtime import ProgramExecutor

        api = CapApi(adapter)
        tools = api.register_tools(ToolRegistry(public_extension_allowlist=TABLETOP_S2_PUBLIC_TOOL_NAMES))
        executor = ProgramExecutor(tools)
        result = executor.execute_program("""
obs = get_observation()
result = dict(controller=tabletop_s2.get_controller_metadata(),
              task=tabletop_s2.get_task_metadata(), context=dict(obs.task_context.metadata),
              base=tabletop_s2.get_base_pose(), torso=tabletop_s2.get_torso_state(),
              wrench=tabletop_s2.get_wrist_wrench(), observation=obs)
""")
        assert result.ok, result.error
        record = result.result
        assert record["base"] == (0.0, 0.0, 0.0)
        assert set(record["observation"].cameras) == {"s2_head_rgbd", "s2_wrist_d405"}
        assert len(record["wrench"]["force_N"]) == len(record["wrench"]["torque_Nm"]) == 3
        assert len(record["torso"]["lifter_rad"]) == 3
        for name in ("controller", "task", "context"):
            assert set(record[name]).isdisjoint({
                "replicate", "placement_mm", "placement_deg", "seeds", "x_m",
                "y_m", "yaw_deg", "layout", "stations", "verified_run_metrics", "case",
                "rotary_evidence", "spindle_evidence", "base_true",
            })

        # Changing the hidden workpiece free joint must not change encoder FK.
        before = record["observation"].robot_state.end_effector_poses["primary"]
        plant = adapter.native_env
        adr = plant.model.joint("workpiece_free").qposadr[0]
        plant.data.qpos[adr] += 0.025
        after = executor.public_namespace()["get_robot_state"]().end_effector_poses["primary"]
        np.testing.assert_allclose(before.position, after.position)
    finally:
        adapter.close()


def test_dev_split_is_duplicate_free():
    """The dev split follows the official three-zone regions and duplicates nothing."""
    import math

    upstream = CLONE / "tabletop_s2" / "layouts"
    regions = json.loads(
        (upstream / "fixed_robot_regions_v7.json").read_text()
    )["regions_table_m"]
    official = json.loads((upstream / "fixed_robot_v7_12.json").read_text())["cases"]
    dev = json.loads(
        (ROOT / "src" / "cap_harness" / "tabletop_s2" / "layouts"
         / "tabletop_s2_dev_12.json").read_text()
    )
    smoke = json.loads(
        (ROOT / "src" / "cap_harness" / "tabletop_s2" / "layouts"
         / "tabletop_s2_dev_smoke_4.json").read_text()
    )
    assert [c["id"] for c in dev["cases"]] == list(range(12))
    assert [c["id"] for c in smoke["cases"]] == [0, 1, 2, 3]
    assert [c["id"] for c in smoke["cases"]] == [c["id"] for c in dev["cases"][:4]]

    def within(zone, x, y, yaw):
        return (
            zone["x"][0] <= x <= zone["x"][1]
            and zone["y"][0] <= y <= zone["y"][1]
            and zone["yaw_deg"][0] <= yaw <= zone["yaw_deg"][1]
        )

    positions = []
    for case in dev["cases"]:
        stations = case["layout"]["stations"]
        assert within(regions["spindle"], *stations["spindle"])
        assert within(regions["rotary"], *stations["rotary"])
        assert within(regions["workpiece"], case["x_m"], case["y_m"], case["yaw_deg"])
        st = {"spindle": stations["spindle"], "rotary": stations["rotary"],
              "workpiece": (case["x_m"], case["y_m"], case["yaw_deg"])}
        # Official min-distance constraints between the three placements.
        assert math.hypot(*(np.subtract(st["rotary"][:2], st["spindle"][:2]))) >= 0.19
        assert math.hypot(*(np.subtract(st["workpiece"][:2], st["rotary"][:2]))) >= 0.135
        assert math.hypot(*(np.subtract(st["workpiece"][:2], st["spindle"][:2]))) >= 0.18
        positions.append(st)
    # Zero duplication against the official 12 (position AND yaw for every station).
    for case in official:
        stations = case["layout"]["stations"]
        official_st = {"spindle": stations["spindle"], "rotary": stations["rotary"],
                       "workpiece": (case["x_m"], case["y_m"], case["yaw_deg"])}
        for mine in positions:
            for name in official_st:
                ox, oy, oyaw = official_st[name]
                x, y, yaw = mine[name]
                assert not (
                    math.hypot(x - ox, y - oy) < 0.02 and abs(yaw - oyaw) < 5.0
                ), f"dev station {name} duplicates official case {case['id']}"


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
