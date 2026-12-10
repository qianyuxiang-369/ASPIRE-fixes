"""Collision-planner regressions using a small scene independent of benchmark layouts."""

from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.contracts import Pose
from cap_harness.errors import ErrorCode
from cap_harness.tabletop_s2 import TabletopS2Adapter, transit_planner as tp
from cap_harness.tabletop_s2.drivers import FixedRobotDrivers

mujoco = pytest.importorskip("mujoco")


@pytest.fixture
def planner():
    joints = "".join(
        f'<body pos="0 0 {i}"><joint name="{name}" type="slide" range="-1 1"/>'
        '<geom size=".01" contype="0" conaffinity="0"/></body>'
        for i, name in enumerate(tp.JOINTS_10[1:], 1)
    )
    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <option><flag filterparent="disable"/></option>
          <worldbody>
            <body name="base_link">
              <body name="torso_link" pos=".3 0 0"><geom name="torso_hull" size=".04"/></body>
              <body name="L_elbow_link">
                <joint name="{tp.JOINTS_10[0]}" type="slide" axis="1 0 0" range="-1 1"/>
                <geom name="elbow_hull" size=".04"/>
                <site name="pneumatic_grasp_tcp"/>
              </body>
              {joints}
            </body>
            <body name="workpiece" pos="0 3 0">
              <freejoint name="workpiece_free"/><geom name="payload" size=".04"/>
            </body>
            <body name="s2_static_fixture" pos="0 -3 0"><geom name="fixture" size=".04"/></body>
          </worldbody>
        </mujoco>
    """)
    return tp.TransitPlanner(model)


def goal_at(x):
    q = np.zeros(10)
    q[0] = x
    return q


def test_robot_membership_uses_body_tree(planner):
    model = planner.model
    assert model.body("base_link").id in planner._robot
    assert model.body("torso_link").id in planner._robot
    assert model.body("L_elbow_link").id in planner._robot
    assert model.body("workpiece").id not in planner._robot
    assert model.body("s2_static_fixture").id not in planner._robot


def test_observed_filter_removes_torso_but_preserves_fixture_points(planner):
    points = np.array([[0.3, 0.0, 0.0], [0.0, -3.0, 0.0]])
    planner.use_observed_scene(points, planner.model.qpos0, holding=False)
    np.testing.assert_array_equal(planner._observed.data, points[1:])


def test_colliding_goal_is_rejected_before_search_with_observed_scene(planner):
    base = planner.model.qpos0
    planner.use_observed_scene(np.empty((0, 3)), base, holding=False)
    assert planner.plan(goal_at(0.0), goal_at(0.3), base) is None
    assert planner.failure_reason == "goal_in_collision"
    assert planner.collision_checks == 2


def test_deadline_is_checked_after_collision_call_inside_segment(planner, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(tp, "time", SimpleNamespace(monotonic=lambda: now[0]))
    collides = planner.collides

    def slow_segment_sample(q, base, *, holding):
        hit = collides(q, base, holding=holding)
        if 0.0 < q[0] < 0.1:
            now[0] = 1.0
        return hit

    monkeypatch.setattr(planner, "collides", slow_segment_sample)
    assert planner.plan(goal_at(0.0), goal_at(0.1), planner.model.qpos0, deadline=0.5) is None
    assert planner.failure_reason == "planning_timeout"
    assert planner.collision_checks == 3


def test_finite_search_exhaustion_reports_no_path(planner):
    assert planner.plan(goal_at(0.0), goal_at(0.6), planner.model.qpos0, max_iters=0) is None
    assert planner.failure_reason == "no_path"


def test_densify_respects_the_shared_deadline(planner):
    with pytest.raises(tp.PlanningDeadlineExceeded):
        planner.densify([goal_at(0.0), goal_at(0.1)], planner.model.qpos0,
                        holding=False, deadline=0.0)
    assert planner.collision_checks == 0


def test_adapter_returns_goal_collision_as_a_planning_error(planner, monkeypatch):
    model = planner.model
    adapter = TabletopS2Adapter()
    adapter._plant = SimpleNamespace(model=model)
    adapter.encoder_qpos = lambda: model.qpos0.copy()
    adapter.get_robot_state = lambda: SimpleNamespace(joint_positions={"primary": np.zeros(7)})

    def tcp_pose(qpos):
        transform = np.eye(4)
        transform[0, 3] = qpos[planner._qpos_adr[0]]
        return transform

    adapter._kinematics = SimpleNamespace(tcp_pose=tcp_pose)
    monkeypatch.setattr(FixedRobotDrivers, "solve_10dof", lambda *args, **kwargs: goal_at(0.3))
    result = adapter.move_observed(
        Pose([0.3, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], "base_link"),
        np.empty((0, 3)), linear=False, payload_pose=None, max_steps=240, check_clearance=True,
    )
    assert not result.ok and result.steps_executed == 0
    assert result.error.code is ErrorCode.PLANNING_FAILED
    assert result.error.details["reason"] == "goal_in_collision"
