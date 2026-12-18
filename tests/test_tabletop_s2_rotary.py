"""Joint S2 grasp/rotary planning on synthetic public observations."""

from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.api import CapApi
from cap_harness.contracts import PointCloud
from cap_harness.registry import TABLETOP_S2_PUBLIC_TOOL_NAMES, ToolRegistry
from cap_harness.tabletop_s2 import rotary_planner as planner
from cap_harness.tabletop_s2.adapter import TabletopS2Adapter
from cap_harness.tabletop_s2.rotary_vision import (
    HALF_HEIGHT_M,
    _casting_clock,
    _fin_angles,
    estimate_rotary,
    horizontal_pose,
)


def ring(radius, angles, height):
    theta = np.radians(angles)
    return np.column_stack(
        (radius * np.cos(theta), radius * np.sin(theta), np.full(theta.shape, height))
    )


def test_rotary_requires_guide_eccentric_and_supports():
    xy = np.array([0.65, 0.15, 0.90])
    angle = 106.0
    face = np.vstack([ring(r, np.arange(0, 360, 5), 0) for r in np.arange(0.003, 0.047, 0.003)])
    patch = ring(0.001, np.arange(0, 360, 60), 0)
    pin = ring(0.0395, np.array([angle + 254]), 0.012) + patch
    guide = ring(0.002, np.arange(0, 360, 45), 0.020)
    posts = [
        ring(0.0288, np.array([angle + offset]), 0.006) + patch for offset in (48.721, 131.279)
    ]
    features = [face, pin, guide, *posts]
    pose = estimate_rotary(np.vstack(features) + xy, 0.8)
    np.testing.assert_allclose(pose, horizontal_pose(xy, angle), atol=1e-7)
    # A partial view of the guide shifts its centroid but not the three
    # independent lower landmarks.
    biased = np.vstack([face, pin, guide + [0.002, -0.001, 0], *posts])
    np.testing.assert_allclose(estimate_rotary(biased + xy, 0.8), pose, atol=1e-7)
    for i in range(len(features)):
        with pytest.raises(ValueError):
            estimate_rotary(np.vstack(features[:i] + features[i + 1 :]) + xy, 0.8)

    # With dense supports, a biased sample of the eccentric pin should not
    # rotate the heading away from the support baseline.
    dense = np.vstack([face, pin + [0.0, 0.0015, 0], guide, *posts, *posts])
    refined = estimate_rotary(dense + xy, 0.8)
    np.testing.assert_allclose(refined[:3, :3], pose[:3, :3], atol=1e-7)


@pytest.mark.parametrize("clock", [0, 62, 190, 359])
def test_casting_clock_wraps_and_requires_asymmetric_ribs(clock):
    points = np.vstack(
        [
            ring(r, angles[np.isfinite(angles)] + clock, 0.010)
            for r, angles in zip([0.025, 0.032, 0.038, 0.044], _fin_angles())
        ]
    )
    assert _casting_clock(points) == pytest.approx(clock, abs=0.25)
    with pytest.raises(ValueError):
        _casting_clock(ring(0.038, np.arange(360), 0.010))


def inputs():
    disk = horizontal_pose([0.56, -0.11, 0.8135], 164)
    fixture = horizontal_pose([0.71, -0.12, 0.9], 70)
    points = ring(0.0475, np.arange(360), 0) + disk[:3, 3]
    return disk, fixture, points, disk[2, 3]


def test_every_grasp_preserves_attachment_through_both_clocked_seats():
    disk, fixture, points, z = inputs()
    pairs = planner.candidates(disk, fixture, points, z)
    assert len({(p.yaw_deg, p.branch) for p in pairs}) == 2 * len(planner.YAW_OFFSETS)
    for p in pairs:
        seat = fixture @ horizontal_pose([0, 0, HALF_HEIGHT_M], planner.CLOCKS[p.branch])
        np.testing.assert_allclose(p.targets["grasp"] @ p.tcp_from_disk, disk, atol=1e-10)
        np.testing.assert_allclose(p.targets["seat"] @ p.tcp_from_disk, seat, atol=1e-10)
        assert p.targets["lift"][2, 3] - p.targets["grasp"][2, 3] >= 0.100
        assert p.targets["above_pins"][2, 3] - p.targets["seat"][2, 3] == pytest.approx(0.034)


def test_preflight_rejects_downstream_failure_and_reuses_pick(monkeypatch):
    seen = []
    encoders = np.zeros(10)

    class Preview:
        def __init__(self, adapter, encoders, scene, disk=None):
            self.public_qpos = encoders.copy()

        def check(self, candidate, stages, *, holding):
            seen.append((candidate.branch, stages[0], holding))
            if stages[0] == "transfer":
                assert self.public_qpos[0] == 2
                self.public_qpos[0] = 99
                if candidate.branch == "B2":
                    return "transfer:goal_ik_failed"
            else:
                self.public_qpos[0] += 1
            return None

    monkeypatch.setattr(planner, "_Preview", Preview)
    adapter = SimpleNamespace(encoder_qpos=lambda: encoders)
    result = planner.plan_rotary_grasp(adapter, np.empty((0, 3)), *inputs())
    assert result["ok"] and result["branch"] == "B1"
    assert result["rejected"]["transfer:goal_ik_failed"] >= 1
    assert seen.count(("B2", "pregrasp", False)) == seen.count(("B2", "breakaway", True))
    assert ("B1", "pregrasp", False) not in seen
    np.testing.assert_array_equal(encoders, np.zeros(10))


def test_no_motion_or_targets_when_all_prefixes_fail(monkeypatch):
    class Reject:
        def __init__(self, adapter, encoders, scene, disk=None):
            self.public_qpos = encoders.copy()

        def check(self, candidate, stages, *, holding):
            assert not holding
            return "hover:clearance_check_failed"

    monkeypatch.setattr(planner, "_Preview", Reject)
    result = planner.plan_rotary_grasp(
        SimpleNamespace(encoder_qpos=lambda: np.zeros(10)), np.empty((0, 3)), *inputs()
    )
    assert result == {
        "ok": False,
        "reason": "no_feasible_grasp",
        "rejected": {"hover:clearance_check_failed": len(planner.YAW_OFFSETS) * 2},
    }


def test_public_tool_rejects_bad_input_before_observing():
    api = CapApi(TabletopS2Adapter())
    tools = api.register_tools(
        ToolRegistry(public_extension_allowlist=TABLETOP_S2_PUBLIC_TOOL_NAMES)
    )
    fn = next(
        t.function
        for t in tools.all_specs(public_only=True)
        if t.name == "tabletop_s2.plan_rotary_grasp"
    )
    assert not fn(PointCloud(np.ones((10, 3)), "camera/head"))["ok"]
    assert not fn(PointCloud(np.eye(3), "base_link"))["ok"]


@pytest.mark.parametrize(
    "obstruction",
    [
        "guide",
        "post",
        "none",
        "lost",
        "shift",
        "clock",
        "nan",
        "invalid_baseline",
        "table",
        "table_invalid_baseline",
        "table_blocked",
        "lost_retract",
    ],
)
def test_example_gates_release_and_checks_free_motion(obstruction):
    from pathlib import Path
    import runpy

    from cap_harness.contracts import Pose

    disk, fixture, mask, z = inputs()
    pair = planner.candidates(disk, fixture, mask, z)[0]
    plan = planner._as_plan(pair)
    if obstruction.startswith("table"):
        first, rotated, points = planner._table_turn(pair, disk, mask, 35)
        pair = planner.candidates(rotated, fixture, points, z)[0]
        plan = {**planner._as_plan(pair), "intermediate": planner._as_plan(first)}
    state = SimpleNamespace(end_effector_poses={}, gripper_positions={"primary": 1.0})
    ok = SimpleNamespace(ok=True)
    seat_z = pair.targets["seat"][2, 3]
    releases = []
    moves = []
    probes = []

    def move(target, payload_pose, max_steps, check_clearance=True):
        state.end_effector_poses["primary"] = target
        moves.append((payload_pose, check_clearance))
        if len(moves) > 8:
            probes.append(target)
        if (obstruction == "lost" and len(moves) == 8) or (
            obstruction == "lost_retract" and len(probes) == 5
        ):
            state.gripper_positions["primary"] = 0.0
        return ok

    def close():
        state.gripper_positions["primary"] = 0.6
        return ok

    def release():
        releases.append(state.end_effector_poses["primary"])
        state.gripper_positions["primary"] = 1.0
        return ok

    def wrench():
        tip = state.end_effector_poses["primary"]
        gap = tip.position[2] - seat_z
        if obstruction.endswith("invalid_baseline"):
            return {"force_N": [np.nan, 0, 0]}
        if obstruction == "table_blocked":
            return {"force_N": [0, 0, 5.0 if probes else 0.0]}
        if (
            obstruction == "shift"
            and probes
            and np.allclose(tip.position[:2], probes[0].position[:2])
        ):
            return {"force_N": [0, 0, 6.0 if gap < 0.0195 else 0.0]}
        if (
            obstruction == "clock"
            and probes
            and np.allclose(tip.quaternion_wxyz, probes[0].quaternion_wxyz)
        ):
            return {"force_N": [0, 0, 6.0 if gap < 0.0125 else 0.0]}
        if obstruction == "nan" and gap < 0.013:
            return {"force_N": [0, np.nan, 0]}
        limit = {"guide": 0.016, "post": 0.009, "lost_retract": 0.0195}.get(obstruction, -np.inf)
        return {"force_N": [0, 0, 6.0 if gap < limit else 0.0]}

    tools = SimpleNamespace(
        plan_rotary_grasp=lambda points: plan,
        transit_10dof=move,
        move_line_10dof=move,
        get_wrist_wrench=wrench,
    )
    namespace = runpy.run_path(
        str(Path("examples/tabletop_s2/rotary_transfer.py")),
        init_globals={
            "localize_object": lambda *args, **kwargs: SimpleNamespace(ok=True, point_cloud=None),
            "get_robot_state": lambda: state,
            "tabletop_s2": tools,
            "Pose": Pose,
            "open_gripper": release,
            "close_gripper": close,
        },
    )
    result = namespace["result"]
    assert [checked for _, checked in moves[:8]] == [
        True,
        True,
        False,
        False,
        True,
        True,
        True,
        True,
    ]
    if obstruction.endswith("invalid_baseline"):
        assert not probes and not releases
        assert result["at"] == "wrist_baseline"
        return
    if obstruction == "table_blocked":
        assert not releases
        assert result["at"] == "table_blocked" and result["retracted"]
        assert state.gripper_positions["primary"] == 0.6
        return
    if obstruction == "table":
        assert len(releases) == 2 and result["stage"] == "released"
        assert releases[0].position[2] == pytest.approx(first.targets["seat"][2, 3])
        assert moves[11:13] == [(None, False), (None, True)]
        assert moves[13:16] == [(None, True), (None, True), (None, False)]
        assert all(part is not None for part, _ in moves[16:])
        return
    assert all(part is not None for part, _ in moves[3:])
    assert bool(releases) == (obstruction in ("none", "shift", "clock"))
    if releases:
        assert result["stage"] == "released"
        assert releases[0].position[2] == pytest.approx(seat_z + 0.0038)
        if obstruction == "shift":
            assert np.linalg.norm(probes[5].position[:2] - probes[0].position[:2]) == pytest.approx(
                0.002
            )
            assert probes[4].position[2] == pytest.approx(seat_z + 0.024)
            np.testing.assert_allclose(probes[4].position[:2], probes[0].position[:2])
            assert probes[5].position[2] == pytest.approx(seat_z + 0.024)
        if obstruction == "clock":
            assert result["offset_deg"] == 0.5
            center = namespace["payload"](releases[0], plan["tcp_from_disk"])
            expected = pair.targets["seat"] @ pair.tcp_from_disk
            np.testing.assert_allclose(center.position[:2], expected[:2, 3] + result["offset_xy_m"])
    elif obstruction == "lost_retract":
        assert result["at"] == "retract" and not result["ok"]
        assert len(probes) == 5
    elif obstruction == "lost":
        assert len(moves) == 8 and result["stage"] == "grasp_failed"
    else:
        assert result["retracted"] is True and not result["ok"]
        assert state.end_effector_poses["primary"].position[2] == pytest.approx(seat_z + 0.034)


@pytest.mark.parametrize("joint", [0.996, -0.999, 0.98])
def test_contact_preview_requires_room_for_retraction(joint):
    preview = object.__new__(planner._Preview)
    preview.arm_limits = np.tile([-1.0, 1.0], (7, 1))
    preview.indices = np.arange(10)
    preview.public_qpos = np.zeros(10)
    preview.current_tcp = lambda: np.eye(4)
    preview.set_payload = lambda pose: None

    def preview_line(target, holding, check_clearance):
        assert holding and check_clearance
        return preview.execute([np.full(10, joint)])

    preview.move_line_10dof = preview_line
    pair = planner.candidates(*inputs())[0]
    reason = preview.check(pair, ("above_pins",), holding=True)
    if abs(joint) > 0.995:
        assert reason == "above_pins:insufficient_joint_margin"
    else:
        assert reason is None


def test_preview_keeps_encoder_snapshot_when_step_budget_is_exceeded():
    preview = object.__new__(planner._Preview)
    preview.indices = np.arange(10)
    preview.public_qpos = np.zeros(10)
    preview.max_steps = 1
    assert not preview.execute([np.ones(10), np.ones(10)])
    assert preview.failure.details["reason"] == "step_budget_exceeded"
    np.testing.assert_array_equal(preview.public_qpos, np.zeros(10))


def test_wrist_stereo_rejects_single_floater_but_keeps_supported_edges(monkeypatch):
    adapter = TabletopS2Adapter()
    depth = np.zeros((8, 10))
    depth[1, 3] = 0.4
    depth[4:6, 6] = 0.41
    frame = dict(
        rgb=np.zeros((8, 10, 3), dtype=np.uint8),
        depth=depth,
        K=np.eye(3),
        T_base_cam=np.eye(4),
        t=1,
    )
    monkeypatch.setattr(adapter, "_require_plant", lambda: object())
    monkeypatch.setattr(
        adapter, "_runtime", (None, SimpleNamespace(get_camera_rgbd=lambda *a, **kw: frame))
    )
    obs = adapter._camera_observation("s2_wrist_d405")
    assert obs.depth_m[1, 3] == 0
    np.testing.assert_allclose(obs.depth_m[4:6, 6], 0.41)
    assert depth[1, 3] == 0.4


@pytest.mark.parametrize("blocked", ["withdraw", "second_pick", "second_transfer", None])
def test_table_turn_requires_both_grasps_and_retraction(monkeypatch, blocked):
    from cap_harness.geometry import pose_to_matrix

    class Preview:
        def __init__(self, adapter, encoders, scene, disk=None):
            self.public_qpos = encoders.copy()

        def check(self, candidate, stages, *, holding):
            if candidate.branch == "table":
                if holding:
                    assert stages == ("transfer", "above_pins", "seat")
                    self.public_qpos[0] = 1
                else:
                    assert stages == ("withdraw", "retreat")
                    assert self.public_qpos[0] == 1
                    self.public_qpos[0] = 2
                    if blocked == "withdraw":
                        return "retreat:clearance_check_failed"
            elif stages[0] == "transfer":
                return "transfer:goal_ik_failed"
            elif self.public_qpos[0] == 2:
                if not holding and blocked == "second_pick":
                    return "hover:clearance_check_failed"
                if holding:
                    assert "seat" in stages
                    if blocked == "second_transfer":
                        return "seat:insufficient_joint_margin"
            return None

    monkeypatch.setattr(planner, "_Preview", Preview)
    inputs0 = inputs()
    disk, fixture, mask, z = inputs0
    original_mask = mask.copy()
    result = planner.plan_rotary_grasp(
        SimpleNamespace(encoder_qpos=lambda: np.zeros(10)), np.empty((0, 3)), *inputs0
    )
    np.testing.assert_array_equal(mask, original_mask)
    if blocked:
        assert not result["ok"] and "targets" not in result and "intermediate" not in result
        return
    first = result["intermediate"]
    assert first["branch"] == "table"
    assert first["turn_deg"] + result["turn_deg"] == pytest.approx(70 + planner.CLOCKS["B2"] - 164)
    placed = pose_to_matrix(first["targets"]["seat"]) @ pose_to_matrix(first["tcp_from_disk"])
    placed[2, 3] -= 0.003
    np.testing.assert_allclose(placed[:3, 3], disk[:3, 3])
    attachment = pose_to_matrix(result["tcp_from_disk"])
    np.testing.assert_allclose(
        pose_to_matrix(result["targets"]["grasp"]) @ attachment, placed, atol=1e-9
    )
    expected = fixture @ horizontal_pose([0, 0, HALF_HEIGHT_M], planner.CLOCKS["B2"])
    np.testing.assert_allclose(
        pose_to_matrix(result["targets"]["seat"]) @ attachment, expected, atol=1e-9
    )


def test_sparse_pin_requires_two_dense_consistent_supports():
    xy = np.array([0.70, -0.08, 0.90])
    angle = 72.0
    face = np.vstack([ring(r, np.arange(0, 360, 5), 0) for r in np.arange(0.003, 0.047, 0.003)])
    patch = ring(0.001, np.arange(0, 360, 30), 0)
    pin = ring(0.0395, np.array([angle + 254]), 0.007)
    guide = ring(0.002, np.arange(0, 360, 45), 0.020)
    a, b = [ring(0.0288, np.array([angle + offset]), 0.006) + patch for offset in (48.721, 131.279)]
    result = estimate_rotary(np.vstack([face, pin, guide, a, b]) + xy, 0.8)
    np.testing.assert_allclose(result, horizontal_pose(xy, angle), atol=1e-7)
    for parts in [
        [pin, guide, a, b[:5]],
        [pin, guide[:4], a, b],
        [pin, guide, a, b + [0, 0.003, 0]],
    ]:
        with pytest.raises(ValueError):
            estimate_rotary(np.vstack([face, *parts]) + xy, 0.8)
