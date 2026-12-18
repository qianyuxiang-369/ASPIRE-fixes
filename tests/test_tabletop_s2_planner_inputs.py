"""Regressions for observed-scene filtering and measured-start normalization."""

import numpy as np
import pytest

from cap_harness.tabletop_s2.adapter import _supported_head_depth
from cap_harness.tabletop_s2.transit_planner import JOINTS_10, TransitPlanner


def test_head_stereo_keeps_a_thin_obstacle():
    depth = np.zeros((11, 12), dtype=np.float32)
    depth[1, 1] = 0.094
    depth[9, 9:11] = [0.276, 0.267]
    depth[2:8, 4] = [0.276, 0.275, 0.277, 0.276, 0.275, 0.276]
    depth[0, 0] = np.nan
    before = depth.copy()

    filtered = _supported_head_depth(depth)

    np.testing.assert_array_equal(filtered[2:8, 4], depth[2:8, 4])
    assert np.count_nonzero(filtered) == 6
    np.testing.assert_array_equal(depth, before)


@pytest.fixture
def planner():
    mujoco = pytest.importorskip("mujoco")
    branches = "".join(
        f'<body pos="0 0 {-i}"><joint name="{joint}" type="hinge" range="-1 1"/>'
        '<geom size=".01" contype="0" conaffinity="0"/></body>'
        for i, joint in enumerate(JOINTS_10[1:], 1)
    )
    model = mujoco.MjModel.from_xml_string(f"""
      <mujoco>
        <compiler angle="radian"/>
        <worldbody>
          <body name="base_link">
            <body pos="0 0 0.1">
              <joint name="{JOINTS_10[0]}" type="slide" axis="1 0 0" range="-1 1"/>
              <geom name="arm" type="box" size=".015 .015 .015" />
              <geom name="observed_air_hose_0_0" type="capsule" fromto="0 .05 -.02 0 .05 .02"
                    size=".003" contype="0" conaffinity="0"/>
              <site name="pneumatic_grasp_tcp"/>
            </body>
            {branches}
          </body>
          <body name="workpiece" pos="0 2 0">
            <freejoint name="workpiece_free"/>
            <geom size=".01"/>
          </body>
        </worldbody>
      </mujoco>
    """)
    return TransitPlanner(model)


def test_hose_mask_retains_a_thin_obstacle_and_collision_detection(planner):
    hose = np.array([0, .053, .1])
    nearby_obstacle = np.array([0, .057, .1])
    # A thin edge intersects the commanded path, but neither endpoint.
    edge = np.array([[.21, .004, .1], [.21, .006, .1]])
    planner.use_observed_scene(np.vstack((hose, nearby_obstacle, edge)), planner.model.qpos0, holding=False)
    np.testing.assert_array_equal(planner._observed.data, np.vstack((nearby_obstacle, edge)))
    start = np.zeros(10)
    goal = start.copy()
    goal[0] = .4
    assert not planner.collides(start, planner.model.qpos0, holding=False)
    assert not planner.collides(goal, planner.model.qpos0, holding=False)
    assert not planner._segment_free(start, goal, planner.model.qpos0, holding=False)
    with pytest.raises(ValueError, match="densified frame collides"):
        planner.densify([start, goal], planner.model.qpos0, holding=False)


def test_only_measured_start_can_be_clamped(planner):
    base = planner.model.qpos0
    start = np.zeros(10)
    start[0] = 1.0000064
    goal = np.zeros(10)
    goal[0] = .9
    route = planner.plan(start, goal, base)
    assert start[0] == 1.0000064
    assert route is not None and route[0][0] == 1
    assert all(planner.valid(q) for q in planner.densify(route, base, holding=False))
    assert planner.plan(goal, start, base) is None
    assert planner.failure_reason == "invalid_joint_target"
    with pytest.raises(ValueError, match="invalid first command"):
        planner.densify([start, goal], base, holding=False)
    with pytest.raises(ValueError, match="densified frame collides / invalid"):
        planner.densify([goal, start, goal], base, holding=False)
    start[0] = 1.000012
    assert planner.plan(start, goal, base) is None


def test_measured_start_correction_checks_both_poses(planner, monkeypatch):
    start = np.zeros(10)
    start[0] = 1.0000064
    goal = np.zeros(10)
    measured = []

    def collides(q, base, *, holding):
        measured.append(float(q[0]))
        return q[0] == 1

    monkeypatch.setattr(planner, "collides", collides)
    assert planner.plan(start, goal, planner.model.qpos0) is None
    assert planner.failure_reason == "start_in_collision"
    assert measured == [1.0000064, 1]


@pytest.mark.parametrize("contact_phase", [False, True])
def test_held_casting_rejects_shallow_nonpad_penetration(planner, contact_phase):
    base = planner.model.qpos0.copy()
    j = planner._part_qpos
    # 0.5 mm into an arm box. The old signed threshold ignored this.
    base[j:j + 3] = [0.0245, 0, 0.1]
    q = np.zeros(10)
    planner.use_observed_scene(np.empty((0, 3)), base, holding=True)
    assert planner.collides(q, base, holding=True, contact_phase=contact_phase)
    planner._pad_geoms.add(planner.model.geom("arm").id)
    assert not planner.collides(q, base, holding=True, contact_phase=contact_phase)
