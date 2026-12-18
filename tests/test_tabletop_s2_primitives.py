"""Unit tests for the 13 Tabletop S2 Phase-2 assembly primitives."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.api import CapApi
from cap_harness.registry import TABLETOP_S2_PUBLIC_TOOL_NAMES, ToolRegistry
from cap_harness.tabletop_s2 import assembly_planning as ap
from cap_harness.tabletop_s2 import assembly_vision as av
from cap_harness.tabletop_s2.rotary_vision import HALF_HEIGHT_M, horizontal_pose

PHASE2_TOOLS = (
    "tabletop_s2.estimate_casting_pose",
    "tabletop_s2.estimate_fixture_pose",
    "tabletop_s2.estimate_in_hand_pose",
    "tabletop_s2.compute_grasp_candidates",
    "tabletop_s2.plan_slide_back_down",
    "tabletop_s2.plan_desk_turn",
    "tabletop_s2.place_on_desk",
    "tabletop_s2.verify_grasp",
    "tabletop_s2.plan_rotary_placement",
    "tabletop_s2.plan_rotary_regrasp",
    "tabletop_s2.plan_spindle_insertion",
    "tabletop_s2.visual_servo_align",
    "tabletop_s2.force_guided_rotary_seat",
    "tabletop_s2.force_guided_spindle_insert",
    "tabletop_s2.verify_seating",
)


def test_all_phase2_primitives_in_public_registry_and_cap_api():
    for name in PHASE2_TOOLS:
        assert name in TABLETOP_S2_PUBLIC_TOOL_NAMES

    adapter = SimpleNamespace(embodiment="tabletop_s2", arms=("primary",))
    api = CapApi(adapter, home_joint_positions={"primary": np.zeros(7)})
    registry = api.register_tools(
        ToolRegistry(public_extension_allowlist=TABLETOP_S2_PUBLIC_TOOL_NAMES)
    )
    registered = {spec.name for spec in registry.all_specs(public_only=True)}
    for name in PHASE2_TOOLS:
        assert name in registered


def test_estimate_table_z_and_drum_axis_fit():
    rng = np.random.default_rng(7)
    x = rng.uniform(0.42, 0.84, 800)
    y = rng.uniform(-0.30, 0.30, 800)
    z = 0.802 + rng.normal(0.0, 0.0005, 800)
    pts = np.column_stack((x, y, z))
    assert av.estimate_table_z(pts) == pytest.approx(0.802, abs=0.002)

    rotary = horizontal_pose([0.68, -0.10, 0.90], 35.0)
    shift_xy = np.array([0.0025, -0.0018])
    angles = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    zs = np.linspace(-0.042, -0.005, 10)
    drum_local = []
    for z_val in zs:
        r = np.interp(z_val, [-0.046, -0.026, 0.0], [0.0450, 0.04583, 0.04693])
        drum_local.append(
            np.column_stack(
                (
                    shift_xy[0] + r * np.cos(angles),
                    shift_xy[1] + r * np.sin(angles),
                    np.full_like(angles, z_val),
                )
            )
        )
    drum_world = np.vstack(drum_local) @ rotary[:3, :3].T + rotary[:3, 3]
    fitted_xy, stats = av.measure_drum_axis(drum_world, rotary)
    np.testing.assert_allclose(fitted_xy, shift_xy, atol=2e-4)
    assert stats["inliers"] >= 100


def test_wide_grasps_and_slide_back_down_geometry_without_45mm_offset():
    disk = horizontal_pose([0.55, -0.08, 0.8135], 120.0)
    grasps = list(ap.wide_grasps(disk, tilts=(18.0,), feeds=(176.88,)))
    assert len(grasps) == 1
    feed, tilt, grip, att = grasps[0]
    assert feed == pytest.approx(176.88)
    assert tilt == pytest.approx(18.0)
    # Only the small carriage margin displaces the waist from the disk.
    np.testing.assert_allclose(grip[:2, 3], disk[:2, 3] - 0.002 * grip[:2, 2], atol=1e-9)
    np.testing.assert_allclose(grip @ att, disk, atol=1e-10)

    slides = list(ap.slide_options(disk, feed, tilt, grip, att))
    assert len(slides) == 4
    for (dx, dz), cand in slides:
        assert cand.targets["hover"][2, 3] - cand.targets["grasp"][2, 3] == pytest.approx(
            dz / 1000.0, abs=1e-9
        )
        assert cand.targets["lift"][2, 3] - cand.targets["grasp"][2, 3] == pytest.approx(
            0.115, abs=1e-9
        )


def test_compute_grasp_candidates_ranks_by_downstream_feasibility(monkeypatch):
    encoders = np.zeros(10)

    class FakePreview:
        def __init__(self, adapter, start, scene, disk=None):
            self.public_qpos = start.copy()

        def solve_10dof(self, target, seed=None):
            return np.zeros(10)

        def check(self, candidate, stages, *, holding):
            return None

    monkeypatch.setattr(ap, "_Preview", FakePreview)
    monkeypatch.setattr(
        ap,
        "GripperClearance",
        lambda model: SimpleNamespace(
            clear=lambda candidate: True, clear_spindle=lambda *args: True
        ),
    )
    adapter = SimpleNamespace(encoder_qpos=lambda: encoders, native_env=SimpleNamespace(model=None))
    disk = horizontal_pose([0.55, -0.08, 0.8135], 120.0)
    rotary = horizontal_pose([0.70, -0.10, 0.90], 10.0)
    spindle = horizontal_pose([0.62, 0.14, 0.91], 40.0)
    res = ap.compute_grasp_candidates(
        adapter, np.empty((0, 3)), disk, rotary=rotary, spindle=spindle, max_candidates=3
    )
    assert res["ok"] is True
    assert len(res["candidates"]) == 3
    assert res["best"]["score"] >= res["candidates"][-1]["score"]
    assert set(res["best"]["targets"]) == {"pregrasp", "hover", "grasp", "breakaway", "lift"}


def test_plan_rotary_placement_and_spindle_insertion_and_regrasp(monkeypatch):
    encoders = np.zeros(10)

    class FakePreview:
        def __init__(self, adapter, start, scene, disk=None):
            self.public_qpos = start.copy()

        def solve_10dof(self, target, seed=None):
            return np.zeros(10)

        def check(self, candidate, stages, *, holding):
            return None

    monkeypatch.setattr(ap, "_Preview", FakePreview)
    monkeypatch.setattr(
        ap,
        "GripperClearance",
        lambda model: SimpleNamespace(
            clear=lambda candidate: True, clear_spindle=lambda *args: True
        ),
    )
    adapter = SimpleNamespace(encoder_qpos=lambda: encoders, native_env=SimpleNamespace(model=None))
    tcp = horizontal_pose([0.55, -0.08, 0.93], 0.0)
    att = np.eye(4)
    rotary = horizontal_pose([0.70, -0.10, 0.90], 10.0)
    spindle = horizontal_pose([0.62, 0.14, 0.91], 40.0)

    p_rot = ap.plan_rotary_placement(adapter, np.empty((0, 3)), tcp, att, rotary, spindle=spindle)
    assert p_rot["ok"] is True
    assert p_rot["branch"] in ("B1", "B2")
    assert set(p_rot["targets"]) == {"transfer", "above_pins", "seat"}

    p_reg = ap.plan_rotary_regrasp(adapter, np.empty((0, 3)), ap.seat_pose(rotary, "B1"), spindle)
    assert p_reg["ok"] is True
    assert "insertion" in p_reg and p_reg["insertion"]["ok"] is True

    p_sp = ap.plan_spindle_insertion(adapter, np.empty((0, 3)), tcp, att, spindle)
    assert p_sp["ok"] is True
    assert set(p_sp["targets"]) == {"transfer", "above_pins", "seat"}


def test_verify_grasp_state_stroke_and_weight_logic(monkeypatch):
    monkeypatch.setattr(
        ap,
        "wrist_wrench_in_base",
        lambda adapter: (np.array([0.0, 0.0, 14.42]), np.zeros(3), np.zeros(3)),
    )
    # jaw_stroke = (1 - 0.35) * 12 mm = 7.8 mm (within 7.775 +/- 2.5 mm)
    state_ok = SimpleNamespace(gripper_positions={"primary": 0.35})
    adapter = SimpleNamespace(get_robot_state=lambda: state_ok)
    assert not ap.verify_grasp_state(adapter)["held"]
    assert not ap.verify_grasp_state(adapter, tare_force_N=[0, 0, 19.82])["held"]
    res_ok = ap.verify_grasp_state(adapter, tare_force_N=[0, 0, 9.0])
    assert res_ok["ok"] is True
    assert res_ok["held"] is True
    assert res_ok["stroke_ok"] is True
    assert res_ok["weight_ok"] is True

    # Empty closed jaw: gripper_pos = 0.0 -> stroke = 12.0 mm (> 11.2 mm) -> not held
    state_empty = SimpleNamespace(gripper_positions={"primary": 0.0})
    res_empty = ap.verify_grasp_state(SimpleNamespace(get_robot_state=lambda: state_empty))
    assert res_empty["held"] is False
    assert res_empty["stroke_ok"] is False


def test_verify_seating_rejects_missing_and_validates_pose(monkeypatch):
    fix = horizontal_pose([0.70, -0.10, 0.90], 15.0)
    seated_true = fix @ horizontal_pose([0.0, 0.0, HALF_HEIGHT_M], av.CLOCKS["B1"])

    def fake_fit(points, prior, path=None, *, gripped=False, max_shift_mm=6.0, max_rot_deg=6.0):
        # Accept only when prior is close to seated_true (not raised +13 mm)
        err = np.linalg.norm(prior[:3, 3] - seated_true[:3, 3])
        if err > 0.008:
            raise ValueError("too far")
        return seated_true, {"inliers": 300, "rms_mm": 0.42, "shift_mm": 0.5, "rotation_deg": 0.3}

    monkeypatch.setattr(av, "fit_part", fake_fit)
    res = av.verify_part_seated(np.zeros((10, 3)), fix, fixture="rotary")
    assert res["ok"] is True
    assert res["seated"] is True
    assert res["lateral_mm"] <= 0.1
    assert res["axial_mm"] <= 0.1


def test_spindle_rejects_rotary_only_branch(monkeypatch):
    with pytest.raises(ValueError):
        ap._spindle_plan(np.eye(4), np.eye(4), "B2")
    wrong = ap.seat_pose(np.eye(4), "B2")

    def fit(points, prior, **kwargs):
        if prior[2, 3] > 0.02:
            raise ValueError
        return wrong, {"inliers": 300, "rms_mm": 0.4}

    monkeypatch.setattr(av, "fit_part", fit)
    assert not av.verify_part_seated([], np.eye(4), fixture="spindle")["seated"]


@pytest.mark.parametrize("fixture", ["rotary", "spindle"])
def test_ik_failure_never_opens_jaws(monkeypatch, fixture):
    from cap_harness.tabletop_s2 import force_assembly as fa

    face = np.eye(4)
    if fixture == "spindle":
        face[:3, :3] = np.eye(3)[:, [1, 2, 0]]
    tcp = ap.seat_pose(face, "B1")
    tcp[:3, 3] += face[:3, 2] * (0.034 if fixture == "rotary" else 0.045)
    ctrl = SimpleNamespace(
        current_tcp=tcp.copy,
        encoder_tcp=tcp.copy,
        step_to_tcp=lambda t: False,
        env_wrench=lambda axis: (0.0, np.zeros(3), np.zeros(3)),
        tare=lambda t: None,
        ticks=0,
        peak_force_N=0.0,
    )
    monkeypatch.setattr(fa, "ForceLoopController", lambda adapter: ctrl)
    adapter = SimpleNamespace(
        get_robot_state=lambda: SimpleNamespace(gripper_positions={"primary": 0.35}),
        set_gripper=lambda v: pytest.fail("unexpected release"),
    )
    execute = fa.force_guided_rotary_seat if fixture == "rotary" else fa.force_guided_spindle_insert
    result = execute(adapter, face, np.eye(4))
    assert not result["ok"] and not result["released"] and result["reason"] == "ik_failed"


def test_backplate_guard_corrects_low_corner_without_changing_attachment_identity():
    from scipy.spatial.transform import Rotation

    disk = horizontal_pose([0.53, -0.11, 0.81], 0.0)
    disk[:3, :3] = Rotation.from_euler("x", 3, degrees=True).as_matrix()
    rel = ap.grip_transform(0.0, 8.0, ap._rigid_desk_height(8.0))
    rel[:2, 3] -= 0.002 * rel[:2, 2]
    assert ap._backplate_gap(disk, disk @ rel) < 0.004
    _, _, grip, att = next(ap.wide_grasps(disk, tilts=(8.0,), feeds=(0.0,)))
    assert ap._backplate_gap(disk, grip) == pytest.approx(0.0045)
    np.testing.assert_allclose(grip @ att, disk, atol=1e-12)
    # The middle placement is level even when the original observation isn't.
    for _, turned in ap._turn_options(disk, np.eye(4)):
        np.testing.assert_allclose(turned[:3, 2], [0, 0, 1])
        np.testing.assert_allclose(turned[:3, 3], disk[:3, 3])


def test_table_ring_cannot_hide_a_low_backplate_or_override_a_high_obstacle():
    disk = horizontal_pose([0.53, -0.11, 0.8 + HALF_HEIGHT_M], 0)
    assert ap._support_offset(disk, None) == 0
    assert ap._support_offset(disk, 0.7985) == pytest.approx(-0.0005)
    assert ap._support_offset(disk, 0.790) == 0
    assert ap._support_offset(disk, 0.803) == pytest.approx(0.003)
    assert not list(ap.wide_grasps(disk, table_z_m=0.805))
    with pytest.raises(ValueError, match="support height"):
        list(ap.wide_grasps(disk, table_z_m=np.nan))


def test_nominal_slide_rejects_carriage_contact():
    mj = pytest.importorskip("mujoco")
    from cap_harness.tabletop_s2.registry import scene_path

    if not scene_path().is_file():
        pytest.skip("requires station CAD")
    check = ap.GripperClearance(mj.MjModel.from_xml_path(str(scene_path())))
    # Check both jaw boxes against the installed CAD, independently of the
    # analytical open-jaw envelope. Exercise both ends of the long edge.
    from scipy.spatial.transform import Rotation

    for pitch in (-12, 12):
        disk = np.eye(4)
        disk[:3, :3] = Rotation.from_euler("xy", [3, pitch], degrees=True).as_matrix()
        grip = disk @ ap.grip_transform(0.0, 8.0, ap._rigid_desk_height(8.0))
        world = grip @ np.linalg.inv(check.tcp)
        corners = []
        for name in ("jaw_back_negative", "jaw_back_positive"):
            geom = check.data.geom(name)
            rot = world[:3, :3] @ geom.xmat.reshape(3, 3)
            center = world[:3, :3] @ geom.xpos + world[:3, 3]
            corners.append(center[2] - np.abs(rot[2]) @ check.model.geom(name).size)
        assert ap._backplate_gap(disk, grip) == pytest.approx(min(corners) + HALF_HEIGHT_M)
    # Place a synthetic upright through the gripper body halfway down the path.
    transfer = ap._rotary_plan(np.eye(4), np.eye(4), "B1")
    center = np.linalg.inv(check.tcp) @ np.r_[check.data.geom("pgc_envelope_0").xpos, 1]
    spindle = np.eye(4)
    spindle[:3, 3] = (transfer.targets["seat"] @ center)[:3] + [0.00360, 0.02094, 0.12888]
    assert not check.clear_spindle(transfer, spindle)
    spindle[0, 3] += 0.6
    assert check.clear_spindle(transfer, spindle)
    for f, t, g, a in ap.wide_grasps(np.eye(4), tilts=(0.0, 12.0, 22.0), feeds=(166.88,)):
        _, candidate = next(ap.slide_options(np.eye(4), f, t, g, a))
        candidate.targets["hover"] = ap.offset(
            ap.offset(g, g[:3, 2] * [1.0, 1.0, 0.0] / np.cos(np.radians(t)), 0.035),
            np.array([0, 0, 1]),
            0.045,
        )
        assert check.clear(candidate) == (t == 22.0)


def test_missing_depth_is_not_visual_convergence(monkeypatch):
    from cap_harness.tabletop_s2 import force_assembly as fa

    tcp = ap.seat_pose(np.eye(4), "B1")
    tcp[2, 3] += 0.034
    ctrl = SimpleNamespace(encoder_tcp=tcp.copy)
    monkeypatch.setattr(fa, "ForceLoopController", lambda a: ctrl)
    adapter = SimpleNamespace(
        get_robot_state=lambda: SimpleNamespace(gripper_positions={"primary": 0.35})
    )

    def missing(*args, **kwargs):
        raise ValueError("no support")

    monkeypatch.setattr(fa, "fit_part", missing)
    result = fa.visual_servo_align(adapter, lambda: np.empty((0, 3)), np.eye(4), np.eye(4))
    assert not result["ok"] and not result["converged"]


def test_force_ticks_count_against_budget_before_commands():
    from cap_harness.tabletop_s2 import force_assembly as fa

    steps = []
    ctrl = object.__new__(fa.ForceLoopController)
    ctrl.ticks = 0
    ctrl.recorder = SimpleNamespace(max_steps=1, step_count=0)
    ctrl._apply_q10 = lambda q: None
    ctrl.q_cmd = np.zeros(10)
    ctrl.adapter = SimpleNamespace(_advance=steps.append)
    for _ in range(4):
        ctrl.tick()
    with pytest.raises(fa.MotionStopped, match="step_budget_exhausted"):
        ctrl.tick()
    assert steps == [5] * 4 and ctrl.recorder.step_count == 1


@pytest.mark.parametrize(
    "fixture,fault",
    [
        (f, mode)
        for f in ("rotary", "spindle")
        for mode in (
            "stuck",
            "overload",
            "supported",
            "opening_failed",
            "withdraw_failed",
            "no_support",
            "transient",
        )
    ]
    + [
        ("rotary", "pin"),
        ("rotary", "pilot"),
        ("rotary", "one_retry"),
        ("rotary", "late_overload"),
        ("rotary", "lost_support"),
        ("spindle", "no_upward_support"),
        ("spindle", "late_overload"),
    ],
)
def test_release_requires_measured_depth_and_support(monkeypatch, fixture, fault):
    from cap_harness.tabletop_s2 import force_assembly as fa

    face = np.eye(4)
    if fixture == "spindle":
        face[:3, :3] = np.eye(3)[:, [1, 2, 0]]
    axis = face[:3, 2]
    seated = ap.seat_pose(face, "B1")
    start = ap.offset(seated, axis, 0.034 if fixture == "rotary" else 0.045)
    measured = start.copy()
    requests = []
    pulse = []

    def step(t):
        if fault != "stuck":
            measured[:] = t
        return True

    def wrench(axis):
        remaining = (measured[:3, 3] - seated[:3, 3]) @ axis
        if fault == "no_support":
            return 0, np.zeros(3), np.zeros(3)
        if fault == "transient":
            if remaining < 0.001:
                pulse.append(remaining)
            return (2 if len(pulse) == 1 else 0), np.zeros(3), np.zeros(3)
        if fault == "pilot" and remaining < 0.019:
            return 2, np.array([0.0, 2.0, 0.0]), np.zeros(3)
        if (fault == "pin" or (fault == "one_retry" and not pulse)) and remaining < 0.012:
            pulse.append(remaining)
            return 0, np.array([2.0, 0.0, 0.0]), np.zeros(3)
        side = np.zeros(3)
        # The pins bear vertical load even when axial preload is backed off.
        if fixture == "spindle" and fault != "no_upward_support" and remaining < 0.001:
            side[2] = 2.0 if measured[2, 3] < start[2, 3] - 0.0005 else 0.0
        if remaining <= 0.0001:
            pulse.append(remaining)
            if fault == "late_overload":
                return (4 if len(pulse) <= 5 else 25), np.array([0.0, 2.5, 0.0]), np.zeros(3)
            if fault == "lost_support" and len(pulse) > 5:
                return 0, side, np.zeros(3)
        return (
            (14 if fault == "overload" else 4 if remaining <= 0.0001 else 0),
            side,
            np.zeros(3),
        )

    def open_jaws(v):
        requests.append(v)
        return SimpleNamespace(ok=fault != "opening_failed", steps_executed=4)

    ctrl = SimpleNamespace(
        current_tcp=measured.copy,
        encoder_tcp=measured.copy,
        step_to_tcp=step,
        env_wrench=wrench,
        tare=lambda t: None,
        ticks=0,
        peak_force_N=0.0,
        tick=lambda: None,
        move_linear=lambda t, speed_mps: fault != "withdraw_failed" and step(t),
    )
    monkeypatch.setattr(fa, "ForceLoopController", lambda a: ctrl)
    adapter = SimpleNamespace(
        get_robot_state=lambda: SimpleNamespace(
            gripper_positions={"primary": 1.0 if requests and fault != "opening_failed" else 0.35}
        ),
        set_gripper=open_jaws,
    )
    execute = fa.force_guided_rotary_seat if fixture == "rotary" else fa.force_guided_spindle_insert
    result = execute(adapter, face, np.eye(4))
    if fault == "late_overload":
        assert result["reason"] == "force_limit"
    if fault in ("no_upward_support", "lost_support"):
        assert result["reason"] == "support_unconfirmed"
    if fault in ("pin", "pilot"):
        assert result["reason"] == fault + "_blocked"
        assert result[fault + "_retries"] == (5 if fault == "pin" else 3)
    if fault == "one_retry":
        assert result["pin_retries"] == 1 and result["clock_turn_deg"] > 0
    assert result["ok"] == (fault in ("supported", "one_retry")), result
    assert result["released"] == (fault in ("supported", "withdraw_failed", "one_retry"))
    assert requests == (
        [1.0] if fault in ("supported", "withdraw_failed", "opening_failed", "one_retry") else []
    )


def test_encoder_reconstructs_both_slides_from_measured_piston():
    from cap_harness.tabletop_s2.adapter import TabletopS2Adapter

    names = ["arm", "piston_travel", "pneumatic_slide_negative", "pneumatic_slide_positive"]
    model = SimpleNamespace(
        key=lambda name: SimpleNamespace(qpos=np.zeros(4)),
        joint=lambda name: SimpleNamespace(qposadr=[names.index(name)]),
    )
    adapter = TabletopS2Adapter()
    adapter._plant = SimpleNamespace(model=model)
    q = adapter.encoder_qpos({"joint_names": ["arm"], "qpos": [1.2], "jaw_position_m": 0.009})
    np.testing.assert_allclose(q, [1.2, 0.009, 0.0045, 0.0045])


def test_spindle_branch_rejected_by_public_tool_and_trace():
    from cap_harness.geometry import matrix_to_pose
    from cap_harness.runtime import ProgramExecutor

    adapter = SimpleNamespace(embodiment="tabletop_s2", arms=("primary",))
    api = CapApi(adapter, home_joint_positions={"primary": np.zeros(7)})
    registry = api.register_tools(
        ToolRegistry(public_extension_allowlist=TABLETOP_S2_PUBLIC_TOOL_NAMES)
    )
    program = ProgramExecutor(registry)
    result = program.execute_program('result=tabletop_s2.estimate_fixture_pose("wrong")')
    assert result.ok and not result.result["ok"] and not result.trace[-1].ok
    tcp = matrix_to_pose(np.eye(4), frame="tcp")
    face = matrix_to_pose(np.eye(4), frame="base_link")
    bad = api.tabletop_s2_plan_spindle_insertion(tcp, face, branch="B2")
    assert bad == {"ok": False, "reason": "invalid_spindle_branch"}
    assert not api.tabletop_s2_force_guided_rotary_seat(face, face)["ok"]


def test_joint_screen_rejects_grip_only_reaching_b2(monkeypatch):
    disk = ap.seat_pose(np.eye(4), "B1")
    meta, grip = next(ap._regrasps(disk))
    monkeypatch.setattr(ap, "_regrasps", lambda d: [(meta, grip)])

    def solve(target, seed=None):
        if seed is None:
            return np.zeros(10)
        return None

    assert list(ap._screen_grips(SimpleNamespace(solve_10dof=solve), disk, np.eye(4))) == []


def test_grasp_weight_rejects_contact_or_malformed_tare(monkeypatch):
    monkeypatch.setattr(
        ap,
        "wrist_wrench_in_base",
        lambda adapter: (np.array([0.0, 0.0, 44.0]), np.zeros(3), np.zeros(3)),
    )
    adapter = SimpleNamespace(
        get_robot_state=lambda: SimpleNamespace(gripper_positions={"primary": 0.35})
    )
    assert not ap.verify_grasp_state(adapter)["held"]
    assert not ap.verify_grasp_state(adapter, tare_force_N=[0.0, 0.0, 9.0])["held"]
    assert not ap.verify_grasp_state(adapter, tare_force_N=[1.0])["ok"]


@pytest.mark.parametrize(
    "stop",
    [
        "rotary_contact",
        "rotary_verification",
        "spindle_verification",
        "complete",
        "second_view",
        "spindle_view",
        "still_occluded",
        "switch",
        "desk_release",
        "switch_plan",
    ],
)
def test_assembly_policy_requires_seating_and_replans_after_lift(stop):
    import runpy

    from cap_harness.api import Pose
    from cap_harness.geometry import matrix_to_pose

    pose = matrix_to_pose(np.eye(4), frame="base_link")
    att = matrix_to_pose(np.eye(4), frame="tcp")
    moves = ("pregrasp", "hover", "grasp", "breakaway", "lift", "transfer", "above_pins")
    plan = dict(ok=True, targets=dict.fromkeys(moves, pose), tcp_from_disk=att, spindle_branch="B1")
    calls = []
    estimates = []

    def grip(tare_force_N=None):
        if tare_force_N is not None:
            assert tare_force_N == [0, 0, 10]
        return dict(
            ok=True,
            jaw_stroke_mm=0,
            stroke_ok=True,
            held=tare_force_N is not None,
            force_world_N=[0, 0, 10],
        )

    def estimate(old):
        new = matrix_to_pose(np.eye(4), frame="tcp")
        estimates.append(new)
        return dict(ok=True, tcp_from_part=new)

    def regrasp(r, s, *, part_pose, branch, desk_pose):
        assert desk_pose is pose
        assert part_pose is pose and branch == "B2"
        calls.append("regrasp")
        if stop in ("switch", "desk_release", "switch_plan"):
            return dict(
                plan,
                desk_switch=dict(
                    placement=dict(plan, targets=dict(plan["targets"], seat=pose)),
                    second={"feed_deg": 156.88, "tilt_deg": 16.0},
                ),
            )
        return plan

    def stage(target, measured):
        assert measured is estimates[3]
        calls.append("stage")
        return {"ok": True, "released": stop != "desk_release"}

    def candidates(*args, **kw):
        if "preferred_grasp" in kw:
            assert kw["preferred_grasp"] == [156.88, 16.0] and "rotary_pose" not in kw
            calls.append("fresh_pick")
            return dict(ok=stop != "switch_plan", best=plan)
        return dict(ok=True, best=plan)

    def insert(measured, s, *, branch):
        assert measured is estimates[5 if stop == "switch" else 3] and branch == "B1"
        calls.append("insertion")
        return plan

    def verify(face, *, fixture):
        calls.append(fixture)
        if fixture == "spindle" and stop in ("second_view", "spindle_view", "still_occluded"):
            if calls.count("spindle") == 1 or stop == "still_occluded":
                return dict(ok=False, seated=False, reason="casting_not_found_on_fixture")
        return dict(
            ok=True,
            seated=stop != fixture + "_verification",
            part_pose=pose,
            branch="B2" if fixture == "rotary" else "B1",
        )

    def move(*args, **kwargs):
        if "spindle" in calls:
            assert args == (plan["targets"]["transfer"],)
            assert kwargs == {"check_clearance": True}
            calls.append("retreat")
            return SimpleNamespace(ok=stop != "spindle_view", error="blocked")
        return SimpleNamespace(ok=True)

    tools = SimpleNamespace(
        place_on_desk=stage,
        estimate_casting_pose=lambda **kw: dict(ok=True, refined=True, pose=pose, table_z_m=0.8),
        estimate_fixture_pose=lambda *a, **kw: dict(ok=True, pose=pose),
        compute_grasp_candidates=candidates,
        verify_grasp=grip,
        estimate_in_hand_pose=estimate,
        transit_10dof=move,
        move_line_10dof=move,
        plan_rotary_placement=lambda *a, **kw: plan,
        visual_servo_align=lambda f, t, **kw: dict(
            ok=True, converged=True, fixture_pose=f, tcp_from_part=t
        ),
        force_guided_rotary_seat=lambda *a: dict(ok=True, released=stop != "rotary_contact"),
        verify_seating=verify,
        plan_rotary_regrasp=regrasp,
        plan_spindle_insertion=insert,
        force_guided_spindle_insert=lambda *a: calls.append("contact")
        or dict(ok=True, released=True),
    )
    state = SimpleNamespace(end_effector_poses={"primary": pose})
    result = runpy.run_path(
        "examples/tabletop_s2/assembly.py",
        init_globals=dict(
            tabletop_s2=tools, Pose=Pose, get_robot_state=lambda: state, close_gripper=move
        ),
    )["result"]
    assert result["ok"] == (stop in ("complete", "second_view", "switch"))
    if not result["ok"]:
        assert result["stage"] == ("spindle_verification" if stop == "still_occluded" else stop)
    expected = ["rotary", "regrasp", "insertion", "contact", "spindle"]
    if stop == "switch":
        expected[2:2] = ["stage", "fresh_pick"]
    elif stop == "desk_release":
        expected = expected[:2] + ["stage"]
    elif stop == "switch_plan":
        expected = expected[:2] + ["stage", "fresh_pick"]
    if stop in ("second_view", "still_occluded"):
        expected.extend(["retreat", "spindle"])
    elif stop == "spindle_view":
        expected.append("retreat")
    assert calls == {"rotary_contact": [], "rotary_verification": ["rotary"]}.get(stop, expected)


def test_servo_pairs_measurements_and_corrects_clock(monkeypatch):
    from cap_harness.tabletop_s2 import force_assembly as fa

    current = ap.seat_pose(np.eye(4), "B1") @ horizontal_pose([0, 0, 0.034], 2)
    current[0, 3] = 0.002
    moves = []

    def move(t, speed_mps):
        current[:] = t
        moves.append(t)
        return True

    ctrl = SimpleNamespace(encoder_tcp=current.copy, current_tcp=current.copy, move_linear=move)
    monkeypatch.setattr(fa, "ForceLoopController", lambda a: ctrl)
    adapter = SimpleNamespace(
        get_robot_state=lambda: SimpleNamespace(gripper_positions={"primary": 0.35})
    )
    head = np.zeros((10, 3))
    wrist = np.ones((10, 3))

    def fit(pts, *args, **kwargs):
        if not pts.any():
            raise ValueError("object occluded")
        return current.copy(), {}

    def drum(pts, face):
        return (np.zeros(2) if pts is wrist else np.array([0.004, 0.0])), {}

    monkeypatch.setattr(fa, "fit_part", fit)
    monkeypatch.setattr(fa, "measure_drum_axis", drum)
    res = fa.visual_servo_align(adapter, lambda: (head, wrist), np.eye(4), np.eye(4), tol_mm=0.3)
    assert res["ok"] and len(moves) >= 2
    assert res["residual_mm"] <= 0.3 and abs(res["clock_error_deg"]) <= 0.45
    np.testing.assert_allclose(res["fixture_pose"].position, 0)


def test_servo_locks_camera_view_preventing_ping_pong(monkeypatch):
    from cap_harness.tabletop_s2 import force_assembly as fa

    current = ap.seat_pose(np.eye(4), "B1") @ horizontal_pose([0.002, 0.0, 0.034], 0.0)
    ctrl = SimpleNamespace(
        encoder_tcp=current.copy,
        current_tcp=current.copy,
        move_linear=lambda t, speed_mps: (current.__setitem__(slice(None), t), True)[1],
    )
    monkeypatch.setattr(fa, "ForceLoopController", lambda a: ctrl)
    adapter = SimpleNamespace(
        get_robot_state=lambda: SimpleNamespace(gripper_positions={"primary": 0.35})
    )
    head = np.ones((10, 3))
    wrist = np.full((10, 3), 2.0)
    seen = []
    calls = [0]

    def fit(pts, *args, **kwargs):
        seen.append(int(pts[0, 0]))
        calls[0] += 1
        if calls[0] >= 2:
            raise ValueError("head temporarily occluded")
        return current.copy(), {}

    monkeypatch.setattr(fa, "fit_part", fit)
    monkeypatch.setattr(fa, "measure_drum_axis", lambda pts, face: (np.zeros(2), {}))
    res = fa.visual_servo_align(adapter, lambda: (head, wrist), np.eye(4), np.eye(4), tol_mm=0.3)
    assert not res["ok"] and res["reason"] == "paired_depth_unresolved"
    # Never switched from view 1 (head) to view 2 (wrist) on iteration 2.
    assert seen == [1, 1, 1]


def test_measure_fixture_face_offset_excludes_pins():
    rng = np.random.default_rng(11)
    fix = horizontal_pose([0.70, -0.10, 0.90], 20.0)
    r = rng.uniform(0.016, 0.043, 400)
    th = rng.uniform(0.0, 2.0 * np.pi, 400)
    # Flat face shifted +2.4 mm in local Z, plus 6.5 mm support posts.
    face_pts = np.column_stack((r * np.cos(th), r * np.sin(th), np.full(400, 0.0024)))
    post_pts = np.column_stack((0.0288 * np.ones(80), np.zeros(80), np.full(80, 0.0065)))
    local = np.vstack((face_pts, post_pts))
    world = local @ fix[:3, :3].T + fix[:3, 3]
    dz = av.measure_fixture_face_offset(world, fix, np.zeros(2), fixture="rotary")
    assert dz is not None
    assert dz == pytest.approx(0.0024, abs=0.0005)


def test_clear_spindle_checks_central_pin_cad():
    mj = pytest.importorskip("mujoco")
    from cap_harness.tabletop_s2.registry import scene_path

    if not scene_path().is_file():
        pytest.skip("requires station CAD")
    check = ap.GripperClearance(mj.MjModel.from_xml_path(str(scene_path())))
    names = {check.model.geom(gid).name for gid, _, _ in check.spindle_cad}
    assert "spindle_upright" in names
    assert "spindle_nose" in names
    assert "spindle_central_pin_side_l" in names
    assert "spindle_short_pin_1" in names


def test_spindle_obstacle_points_covers_nose_pins_and_upright():
    pose = np.eye(4)
    pose[:3, :3] = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    pose[:3, 3] = np.array([0.60, 0.14, 0.89])
    pts = av.spindle_obstacle_points(pose)
    local = (pts - pose[:3, 3]) @ pose[:3, :3]
    # Nose cylinder (r=47 mm, w in [-49, 0] mm)
    nose_mask = (np.abs(np.linalg.norm(local[:, :2], axis=1) - 0.047) < 1e-3) & (
        local[:, 2] <= 1e-4
    )
    assert nose_mask.sum() >= 100
    # Central pin protruding to w=+32 mm
    pin_mask = (np.linalg.norm(local[:, :2], axis=1) < 0.008) & (local[:, 2] > 0.025)
    assert pin_mask.sum() >= 12
    # Upper short pins around [+-19, +21.64, +7] mm
    short_mask = (
        (np.abs(np.abs(local[:, 0]) - 0.019) < 0.006)
        & (np.abs(local[:, 1] - 0.02164) < 0.006)
        & (local[:, 2] > 0.004)
    )
    assert short_mask.sum() >= 16


def test_solve_dls_projects_torso_pitch_sum_at_ceiling():
    mj = pytest.importorskip("mujoco")
    from cap_harness.tabletop_s2 import force_assembly as fa
    from cap_harness.tabletop_s2.kinematics import LIFTER_COMMAND_LIMIT_RAD
    from cap_harness.tabletop_s2.registry import scene_path
    from cap_harness.tabletop_s2.transit_planner import JOINTS_10

    if not scene_path().is_file():
        pytest.skip("requires station CAD")
    model = mj.MjModel.from_xml_path(str(scene_path()))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key("installed").id)
    # Place torso right at the -29.5 deg pitch ceiling with an extended arm posture.
    q10 = np.array([1.30, -0.74, -0.07, -0.78, 2.84, -0.82, -1.01, 0.9149, -0.2917, -1.1381])
    q10[7:10] *= LIFTER_COMMAND_LIMIT_RAD / abs(float(np.sum(q10[7:10])))
    for name, val in zip(JOINTS_10, q10):
        data.qpos[model.joint(name).qposadr[0]] = val
    adapter = SimpleNamespace(
        native_env=SimpleNamespace(model=model),
        encoder_qpos=lambda: data.qpos.copy(),
    )
    ctrl = fa.ForceLoopController(adapter)
    T0 = ctrl.current_tcp()
    for step in range(1, 21):
        T = T0.copy()
        T[:3, 3] = T0[:3, 3] + np.array([0.001 * step, 0.0005 * step, 0.0])
        q_next, pos_err, rot_err = ctrl.solve_dls(T, iters=32, damping=0.01, weights=np.ones(10))
        assert pos_err < 1e-4
        assert rot_err < 1e-3
        assert abs(float(np.sum(q_next[7:10]))) <= LIFTER_COMMAND_LIMIT_RAD + 1e-8
        ctrl.q_cmd = q_next


def test_spindle_short_pin_retry_lifts_along_up_perp(monkeypatch):
    from cap_harness.tabletop_s2 import force_assembly as fa

    face = np.eye(4)
    face[:3, :3] = np.eye(3)[:, [1, 2, 0]]  # axis = +X, up = +Z
    axis = face[:3, 2]
    seated = ap.seat_pose(face, "B1")
    start = ap.offset(seated, axis, 0.045)

    class ShortPinController:
        def __init__(self, adapter):
            self.adapter = adapter
            self.tcp = start.copy()
            self.peak_force_N = 0.0
            self.ticks = 0
            self.recorder = None

        def tare(self, seconds=0.2):
            self.ticks += 5

        def current_tcp(self):
            return self.tcp.copy()

        def encoder_tcp(self):
            return self.tcp.copy()

        def env_wrench(self, ax):
            gap = float((self.tcp[:3, 3] - face[:3, 3]) @ ax) - HALF_HEIGHT_M
            up_offset = float(self.tcp[2, 3] - start[2, 3])
            # Block at w=6.0 mm short-pin tips until lifted by >= 0.5 mm in +Z.
            if 0.0055 <= gap <= 0.0080 and up_offset < 0.0005:
                return 3.0, np.array([0.0, 0.0, 1.5]), np.zeros(3)
            if gap <= 0.004:
                sup = 2.0 if up_offset <= 0.0002 else 0.0
                return (4.0 if gap <= 0.003 else 0.0), np.array([0.0, 0.0, sup]), np.zeros(3)
            return 0.0, np.zeros(3), np.zeros(3)

        def step_to_tcp(self, target):
            self.tcp = target.copy()
            self.ticks += 1
            return True

        def tick(self):
            self.ticks += 1

        def move_linear(self, target, speed_mps=0.03):
            self.tcp = target.copy()
            return True

    adapter = SimpleNamespace(
        jaw=0.25,
        get_robot_state=lambda: SimpleNamespace(gripper_positions={"primary": adapter.jaw}),
        set_gripper=lambda v: (
            setattr(adapter, "jaw", v) or SimpleNamespace(ok=True, steps_executed=5)
        ),
    )
    monkeypatch.setattr(fa, "ForceLoopController", ShortPinController)
    res = fa.force_guided_spindle_insert(adapter, face, np.eye(4))
    assert res["ok"] and res["bottomed"] and res["released"], res
    assert res["pin_retries"] >= 1


def test_transit_planner_under_desk_shadow_box():
    mj = pytest.importorskip("mujoco")
    from cap_harness.tabletop_s2.registry import scene_path
    from cap_harness.tabletop_s2.transit_planner import TransitPlanner

    if not scene_path().is_file():
        pytest.skip("requires station CAD")
    model = mj.MjModel.from_xml_path(str(scene_path()))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key("installed").id)
    planner = TransitPlanner(model)
    rng = np.random.default_rng(7)
    # Synthetic desk cloud at z = 0.80 m
    pts = np.column_stack(
        (rng.uniform(0.3, 0.9, 600), rng.uniform(-0.3, 0.3, 600), np.full(600, 0.80))
    )
    planner.use_observed_scene(pts, data.qpos, holding=False)
    assert planner._under_desk_box is not None
    lo, hi = planner._under_desk_box
    assert hi[2] == pytest.approx(0.755, abs=1e-4)
    assert lo[2] < 0.25


@pytest.mark.parametrize("disagree", ["seated", "branch", "position", None])
def test_seating_uses_independent_camera_evidence(monkeypatch, disagree):
    matrices = [np.eye(4), np.eye(4)]
    if disagree == "position":
        matrices[1][0, 3] = 0.008
    calls = []

    def fit(points, fix, fixture):
        index = int(points[0, 0])
        calls.append(index)
        return dict(
            ok=True,
            seated=not (index and disagree == "seated"),
            branch="B2" if index and disagree == "branch" else "B1",
            part_matrix=matrices[index],
        )

    monkeypatch.setattr(av, "verify_part_seated", fit)
    views = [("head", np.zeros((1, 3))), ("wrist", np.ones((1, 3)))]
    result = av.verify_seating_views(views, np.eye(4), "rotary")
    assert calls == [0, 1]
    assert result["seated"] == (disagree is None)
    if disagree:
        assert not result["ok"] and result["reason"] == "conflicting_views"


def test_desk_turn_plan_checks_both_picks_and_retreat(monkeypatch):
    checked = []

    class Preview:
        def __init__(self, adapter, start, scene, disk=None):
            self.public_qpos = start.copy()
            self.indices = list(range(10))

        def solve_10dof(self, target, seed=None):
            return np.zeros(10)

        def check(self, candidate, stages, *, holding):
            checked.append((stages, holding))
            for stage in stages:
                assert candidate.targets[stage].shape == (4, 4)

    monkeypatch.setattr(ap, "_Preview", Preview)
    monkeypatch.setattr(
        ap,
        "GripperClearance",
        lambda model: SimpleNamespace(
            clear=lambda candidate: True, clear_spindle=lambda *args: True
        ),
    )
    adapter = SimpleNamespace(
        encoder_qpos=lambda: np.zeros(10), native_env=SimpleNamespace(model=None)
    )
    disk = horizontal_pose([0.55, -0.08, 0.81], 120)
    plan = ap.plan_desk_turn(adapter, np.empty((0, 3)), disk, np.eye(4), np.eye(4))
    assert plan["ok"] and plan["turn_deg"] != 0
    assert plan["rotary"]["branch"] in ap.CLOCKS
    assert set(plan["second"]["targets"]) == {"pregrasp", "hover", "grasp", "breakaway", "lift"}
    assert checked.count((("pregrasp", "hover", "grasp"), False)) == 2
    assert (("withdraw",), False) in checked
    assert checked.count((("breakaway", "lift"), True)) == 2
    assert checked.count((("transfer", "above_pins", "seat"), True)) == 2


@pytest.mark.parametrize("failure", ["lift", "transfer"])
def test_desk_rejects_a_second_pick_that_cannot_deliver(monkeypatch, failure):
    from collections import Counter

    start = np.zeros(10)
    retreat = np.arange(10, dtype=float)
    seen = []

    class Preview:
        def __init__(self, adapter, encoders, scene, disk=None):
            np.testing.assert_array_equal(encoders, start)
            self.public_qpos = encoders.copy()

        def check(self, candidate, stages, *, holding):
            seen.append(stages[0])
            if stages[0] == "pregrasp":
                np.testing.assert_array_equal(self.public_qpos, retreat)
            if failure in stages:
                return failure + ":clearance_check_failed"
            return None

    monkeypatch.setattr(ap, "_Preview", Preview)
    monkeypatch.setattr(
        ap,
        "GripperClearance",
        lambda model: SimpleNamespace(clear=lambda c: True, clear_spindle=lambda *args: True),
    )
    adapter = SimpleNamespace(encoder_qpos=lambda: start, native_env=SimpleNamespace(model=None))
    rejected = Counter()
    disk = np.eye(4)
    result = ap._second_delivery(
        adapter,
        None,
        disk,
        SimpleNamespace(public_qpos=retreat),
        [next(ap.wide_grasps(disk))],
        disk,
        disk,
        ["B1"],
        rejected,
    )
    assert result is None
    assert rejected["second:" + failure + ":clearance_check_failed"]
    assert ("transfer" in seen) == (failure == "transfer")


def test_rotary_route_resets_lift_and_rescreens_every_height():
    from collections import Counter

    heights = []
    lifted = np.arange(10, dtype=float)
    held = SimpleNamespace(public_qpos=lifted.copy())

    def check(pair, stages, *, holding):
        assert holding
        np.testing.assert_array_equal(held.public_qpos, lifted)
        held.public_qpos[:] = -1
        if len(heights) == 1:
            return "transfer:goal_in_collision"
        return None

    def clear(pair, spindle):
        heights.append(pair.targets["transfer"][2, 3] - pair.targets["seat"][2, 3])
        return len(heights) != 2

    held.check = check
    rejected = Counter()
    route = ap._rotary_route(
        held,
        lifted,
        np.eye(4),
        np.eye(4),
        "B2",
        SimpleNamespace(clear_spindle=clear),
        np.eye(4),
        rejected,
    )
    assert route.branch == "B2"
    assert heights == pytest.approx([0.16, 0.12, 0.09])
    assert rejected == {"transfer:goal_in_collision": 1, "rotary:spindle_clearance": 1}


@pytest.mark.parametrize("fault", ["missing", "early", "overload", "supported", "stuck"])
def test_desk_release_rechecks_depth_and_load(monkeypatch, fault):
    from cap_harness.tabletop_s2 import force_assembly as fa

    measured = horizontal_pose([0, 0, 0.018], 0)
    requests = []

    def step(pose):
        if fault != "stuck":
            measured[:] = pose
        return True

    def wrench(axis):
        f = 3.0 if measured[2, 3] < 0.0001 else 0.0
        f = dict(missing=0.0, early=3.0, overload=11.0).get(fault, f)
        return f, np.zeros(3), np.zeros(3)

    ctrl = SimpleNamespace(
        current_tcp=measured.copy,
        encoder_tcp=measured.copy,
        step_to_tcp=step,
        env_wrench=wrench,
        tick=lambda: None,
        tare=lambda: None,
        move_linear=lambda pose, speed_mps: step(pose),
    )
    monkeypatch.setattr(fa, "ForceLoopController", lambda adapter: ctrl)
    adapter = SimpleNamespace(
        get_robot_state=lambda: SimpleNamespace(
            gripper_positions={"primary": 1 if requests else 0.4}
        ),
        set_gripper=lambda value: requests.append(value)
        or SimpleNamespace(ok=True, steps_executed=1),
    )
    result = fa.place_on_desk(adapter, np.eye(4), np.eye(4))
    if fault == "stuck":
        assert result["reason"] == "tracking_error"
    assert result["ok"] == result["released"] == (fault == "supported")
    assert requests == ([1.0] if fault == "supported" else [])


def test_manual_slide_and_regrasp_stay_in_broad_sector():
    assert ap._broad_sector(196.88) and ap._broad_sector(-183.12)
    for feed in (86.88, -24, 197, float("nan")):
        rejected = ap.plan_slide_back_down(None, None, np.eye(4), feed_deg=feed)
        assert rejected["reason"] == "outside_broad_sector"
    for _, candidate in ap._regrasps(np.eye(4)):
        assert ap._broad_sector(candidate.yaw_deg)


def test_desk_reuses_only_identical_failed_picks(monkeypatch):
    from collections import Counter

    checked = []

    class Preview:
        def __init__(self, adapter, start, scene, disk=None):
            self.public_qpos = start.copy()

        def check(self, candidate, stages, *, holding):
            checked.append(candidate)
            return "lift:blocked"

    monkeypatch.setattr(ap, "_Preview", Preview)
    monkeypatch.setattr(ap, "GripperClearance", lambda m: SimpleNamespace(clear=lambda c: True))
    disk = np.eye(4)
    grip = next(ap.wide_grasps(disk))
    options = list(ap.slide_options(disk, *grip))
    adapter = SimpleNamespace(
        encoder_qpos=lambda: np.zeros(10), native_env=SimpleNamespace(model=None)
    )
    for repeat in (1, 2):
        rejected = Counter()
        assert not list(ap._pick_previews(adapter, None, disk, options * 2, rejected))
        assert len(checked) == repeat * len(options)
        assert rejected["lift:blocked"] == len(options) * 2


@pytest.mark.parametrize("fault", ["few", "noisy", "shift", "rotation", "ok"])
def test_desk_prior_requires_fresh_reliable_depth(monkeypatch, fault):
    from cap_harness.geometry import matrix_to_pose

    prior = np.eye(4)
    observation = np.ones((512, 3))
    fit = prior.copy()
    fit[0, 3] = 0.001
    stats = dict(inliers=512, rms_mm=0.34, shift_mm=1.0, rotation_deg=0.7)
    stats.update(
        {
            "few": dict(inliers=100),
            "noisy": dict(rms_mm=1.2),
            "shift": dict(shift_mm=6.0),
            "rotation": dict(rotation_deg=6.0),
        }.get(fault, {})
    )

    def fit_part(head, guess, *, gripped):
        assert head is observation and not gripped
        np.testing.assert_allclose(guess, prior)
        return fit, stats

    monkeypatch.setattr(av, "fit_part", fit_part)
    adapter = SimpleNamespace(embodiment="tabletop_s2", arms=("primary",))
    api = CapApi(adapter, home_joint_positions={"primary": np.zeros(7)})
    monkeypatch.setattr(api, "_tabletop_s2_camera_points", lambda names: (observation, None))
    pose = matrix_to_pose(prior, frame="base_link")
    result = api.tabletop_s2_estimate_casting_pose(desk_prior=pose)
    if fault == "ok":
        assert result["refined"] and result["pose"].position[0] == pytest.approx(0.001)
    else:
        assert not result["ok"] and "pose" not in result


def test_rotary_unwind_deadband_limits_and_search_exclusion():
    from cap_harness.tabletop_s2.force_assembly import _rotary_unwind_deg

    assert _rotary_unwind_deg(0.0012, -0.31, 0) == 0
    assert _rotary_unwind_deg(0.0015, 0.15, 0) == 0
    assert _rotary_unwind_deg(0.0015, -1.2, 1) == 0
    assert _rotary_unwind_deg(0.0015, -0.4, 0) == pytest.approx(1.2)
    assert _rotary_unwind_deg(0.0015, 0.2, 0) == pytest.approx(-0.65)
    assert _rotary_unwind_deg(0.0009, 0.7, 0) == pytest.approx(-0.7)
    assert _rotary_unwind_deg(0.0009, 2, 0) == pytest.approx(-0.8)
    assert _rotary_unwind_deg(-0.0001, 0.03, 0) == 0
    assert _rotary_unwind_deg(-0.0001, -0.1, 0) == pytest.approx(-0.6)
    assert _rotary_unwind_deg(-0.0001, 0.3, 1) == 0


@pytest.mark.parametrize("fault", ["none", "lost_support", "overload", "ik"])
def test_pin_pivot_preserves_hole_and_rechecks_support(monkeypatch, fault):
    from cap_harness.tabletop_s2 import force_assembly as fa

    face = horizontal_pose([0.61, -0.1, 0.90], 45.0)
    part = ap.seat_pose(face, "B2")
    normal = face[:3, 2]
    phi = np.radians(254)
    radial = face[:3, :2] @ np.array([np.cos(phi), np.sin(phi)])
    tangent = np.cross(normal, radial)
    att = np.linalg.inv(ap.grip_transform(166.88, 8, 0.01))
    measured = ap.offset(part, normal, 0.034) @ np.linalg.inv(att)
    requests, arc = [], []

    def step(target):
        before = measured @ att
        after = target @ att
        if (
            abs((before[:3, 3] - after[:3, 3]) @ normal) < 1e-9
            and np.linalg.norm(before[:3, :3] - after[:3, :3]) > 1e-6
        ):
            if fault == "ik":
                return False
            if not arc:
                pin = before[:3, 3] + radial * 0.0395
                arc.append((pin, before[:3, :3]))
            pin, initial_rotation = arc[0]
            # The nominal point on the casting coincident with the pin must
            # stay fixed, even with a nonzero TCP offset and a tilted gripper.
            np.testing.assert_allclose(
                after[:3, 3] + after[:3, :3] @ initial_rotation.T @ (radial * 0.0395),
                pin,
                atol=1e-10,
            )
            arc.append(after)
        measured[:] = target
        return True

    def wrench(axis):
        gap = ((measured @ att)[:3, 3] - part[:3, 3]) @ axis
        if arc and fault == "overload":
            return 14.0, np.zeros(3), np.zeros(3)
        if arc and fault == "lost_support":
            return 0.0, np.zeros(3), np.zeros(3)
        if gap <= 0.0017:
            return 3.0, np.zeros(3), np.zeros(3)
        if 0.003 < gap < 0.004:
            return 0.5, tangent * 1.1, np.zeros(3)
        return 0.0, np.zeros(3), np.zeros(3)

    ctrl = SimpleNamespace(
        current_tcp=measured.copy,
        encoder_tcp=measured.copy,
        step_to_tcp=step,
        env_wrench=wrench,
        tare=lambda t: None,
        tick=lambda: None,
        ticks=0,
        peak_force_N=0.0,
        move_linear=lambda t, speed_mps: step(t),
    )
    monkeypatch.setattr(fa, "ForceLoopController", lambda a: ctrl)

    def open_jaws(value):
        requests.append(value)
        return SimpleNamespace(ok=True, steps_executed=4)

    adapter = SimpleNamespace(
        get_robot_state=lambda: SimpleNamespace(
            gripper_positions={"primary": 1.0 if requests else 0.35}
        ),
        set_gripper=open_jaws,
    )
    result = fa.force_guided_rotary_seat(adapter, face, att)
    assert (
        result["reason"]
        == {
            "none": None,
            "lost_support": "support_unconfirmed",
            "overload": "force_limit",
            "ik": "ik_failed",
        }[fault]
    ), result
    assert result["released"] == (fault == "none")
    assert requests == ([1.0] if fault == "none" else [])
    if fault == "none":
        assert len(arc) == 81
        assert result["pin_pivot_deg"] == pytest.approx(-1.2)


@pytest.mark.parametrize("mode", ["refine", "unreachable", "jump", "collision"])
def test_loaded_line_refines_ik_without_skipping_validation(mode):
    from cap_harness.tabletop_s2.drivers import MAX_JOINT_JUMP_RAD, FixedRobotDrivers

    driver = object.__new__(FixedRobotDrivers)
    driver.ad = SimpleNamespace(native_env=None)
    driver.current_tcp = lambda: np.eye(4)
    driver.current_10dof = lambda: np.zeros(10)
    driver.public_qpos = np.zeros(10)
    driver.trace = None
    checked, executed, queries = [], [], []

    def solve(target, previous, **kwargs):
        queries.append(target[0, 3])
        if mode == "unreachable":
            return None
        if mode == "jump":
            return np.ones(10)
        q = previous.copy()
        q[0] = target[0, 3] * 40
        return q

    def validate(waypoints, qpos, **kwargs):
        assert kwargs["holding"]
        checked.extend(waypoints)
        if mode == "collision":
            raise ValueError("blocked")
        return waypoints

    driver.planner = SimpleNamespace(
        valid=lambda q: True, measured_start=lambda q: q, densify=validate
    )
    driver.solve_10dof = solve
    driver.execute = lambda waypoints: executed.extend(waypoints) or True
    target = np.eye(4)
    target[0, 3] = 0.008
    ok = driver.move_line_10dof(target, holding=True, check_clearance=True)
    assert ok == (mode == "refine")
    if ok:
        np.testing.assert_allclose(checked, executed)
        assert len(executed) > 3
        assert np.max(np.abs(np.diff(executed, axis=0))) <= MAX_JOINT_JUMP_RAD
        assert executed[-1][0] == pytest.approx(0.32)
    else:
        assert not executed
        assert len(queries) < 15
        assert (
            driver.failure.details["reason"]
            == {
                "collision": "clearance_check_failed",
                "jump": "ik_branch_jump",
                "unreachable": "waypoint_ik_failed",
            }[mode]
        )


def test_switch_preserves_original_footprint_and_opposite_broad_faces():
    disk = horizontal_pose([0.52, -0.12, 0.81], 73)
    poses = list(ap._switch_poses(disk))
    assert poses
    for target, feed, next_feed, tilt in poses:
        np.testing.assert_allclose(target[:3, 3], disk[:3, 3])
        assert ap._broad_sector(feed) and ap._broad_sector(next_feed)
        assert abs((next_feed - feed + 180) % 360 - 180) == pytest.approx(140)
        _, _, grip, att = next(ap.wide_grasps(target, tilts=(tilt,), feeds=(feed,)))
        assert ap._backplate_gap(target, grip) >= 0.004
        np.testing.assert_allclose(grip @ att, target, atol=1e-9)
    assert list(ap._switch_poses(None)) == []


@pytest.mark.parametrize("success", [True, False])
def test_spindle_route_restores_held_start_before_each_standoff(monkeypatch, success):
    from collections import Counter

    initial = np.arange(12, dtype=float)
    state = SimpleNamespace(public_qpos=initial.copy())
    attempts = []

    def check(held, plan):
        np.testing.assert_array_equal(held.public_qpos, initial)
        assert plan.branch == "B1"
        held.public_qpos[:] = -1
        attempts.append(plan.targets["transfer"][2, 3])
        return None if success and len(attempts) == 2 else "seat:collision"

    monkeypatch.setattr(ap, "_screen_transfer", check)
    rejected = Counter()
    result = ap._spindle_route(state, np.eye(4), np.eye(4), rejected)
    assert bool(result) == success
    assert len(attempts) == len(set(attempts)) == (2 if success else 5)
    assert rejected["entry:seat:collision"] == (1 if success else 5)


@pytest.mark.parametrize("bad_feed,tilt", [(50, 16), (156.88, 31)])
def test_desk_switch_rejects_unvalidated_grasp_hints(monkeypatch, bad_feed, tilt):
    monkeypatch.setattr(ap, "_Preview", lambda *a: None)
    result = ap.compute_grasp_candidates(
        SimpleNamespace(encoder_qpos=lambda: np.zeros(10)),
        np.empty((0, 3)),
        np.eye(4),
        spindle=np.eye(4),
        preferred_grasp=(bad_feed, tilt),
    )
    assert result["reason"] == "invalid_switch_grasp"


def test_branch_ik_solves_from_scratch_and_respects_limits():
    from cap_harness.tabletop_s2.branch_ik import BranchIK
    from cap_harness.tabletop_s2.kinematics import LIFTER_COMMAND_LIMIT_RAD, TCP_SITE
    from cap_harness.tabletop_s2.transit_planner import JOINTS_10

    mj = pytest.importorskip("mujoco")
    # A small redundant chain makes this independent of the external station assets.
    bodies = []
    for i, name in enumerate(JOINTS_10):
        axis = "1 0 0" if i < 7 else "0 1 0"
        bodies.append(
            f'<body><joint name="{name}" type="slide" axis="{axis}" range="-1 1"/>'
            '<geom type="sphere" size=".01"/>'
        )
    xml = (
        "<mujoco><worldbody>"
        + "".join(bodies)
        + f'<site name="{TCP_SITE}"/>'
        + "</body>" * 10
        + "</worldbody></mujoco>"
    )
    model = mj.MjModel.from_xml_string(xml)
    original = np.zeros(10)
    target = np.eye(4)
    target[:2, 3] = [0.3, 0.35]
    solver = BranchIK(model, original)
    solution = next(solver.solutions(target, original))
    np.testing.assert_allclose(solution[:7].sum(), 0.3, atol=0.00015)
    np.testing.assert_allclose(solution[7:].sum(), 0.35, atol=0.00015)
    np.testing.assert_array_equal(original, np.zeros(10))
    target[1, 3] = LIFTER_COMMAND_LIMIT_RAD + 0.05
    assert list(solver.solutions(target, original)) == []


@pytest.mark.parametrize("fault", ["withdraw", "spindle", None])
def test_regrasp_switch_requires_withdrawal_and_second_delivery(monkeypatch, fault):
    from collections import Counter

    disk = horizontal_pose([0.65, -0.15, 0.92], 170)
    desk = horizontal_pose([0.51, -0.06, 0.81], 0)
    adapter = SimpleNamespace(encoder_qpos=lambda: np.zeros(10))
    _, grip = next(ap._regrasps(disk))
    mid = ap._desk_transfer(desk, grip.tcp_from_disk)
    option = next(ap.wide_grasps(desk))
    state = SimpleNamespace(public_qpos=np.ones(10), indices=np.arange(10))
    executed = []

    def retreat(candidate, stages, *, holding):
        assert stages == ("withdraw",) and not holding
        executed.append("withdraw")
        return "withdraw:collision" if fault == "withdraw" else None

    def second(adapter, scene, observed, staged, spindle, options, rejected, after):
        np.testing.assert_array_equal(observed, disk)
        np.testing.assert_array_equal(staged, desk)
        np.testing.assert_array_equal(after, state.public_qpos)
        executed.append("entry")
        return None if fault == "spindle" else {"ok": True}

    release = SimpleNamespace(public_qpos=np.zeros(10), indices=np.arange(10), check=retreat)
    monkeypatch.setattr(ap, "_Preview", lambda *args: release)
    monkeypatch.setattr(ap, "_switch_options", lambda *args: [((desk, mid, option), grip)])
    monkeypatch.setattr(ap, "_pick_previews", lambda *args, **kw: [(*args[3][0], state)])
    monkeypatch.setattr(ap, "_screen_transfer", lambda *args: None)
    monkeypatch.setattr(ap, "_desk_spindle_pick", second)
    result = ap._regrasp_switch(adapter, None, None, disk, np.eye(4), desk, Counter())
    assert (result is not None) == (fault is None)
    assert executed == (["withdraw"] if fault == "withdraw" else ["withdraw", "entry"])


@pytest.mark.parametrize("seed", [[0.0] * 9, [0.0] * 11, [float("nan")] * 10])
def test_pregrasp_rejects_invalid_seeds_before_planning(seed):
    from cap_harness.geometry import matrix_to_pose

    api = CapApi.__new__(CapApi)
    target = matrix_to_pose(np.eye(4), frame="base_link")
    result = api.tabletop_s2_transit(target, pregrasp_seed=seed)
    assert not result.ok and result.steps_executed == 0
    assert "pregrasp_seed" in result.error.message


def test_pregrasp_seed_not_permitted_with_payload():
    from cap_harness.geometry import matrix_to_pose

    api = CapApi.__new__(CapApi)
    target = matrix_to_pose(np.eye(4), frame="base_link")
    result = api.tabletop_s2_transit(target, payload_pose=target, pregrasp_seed=[0.0] * 10)
    assert not result.ok and "empty hand" in result.error.message


def test_seeded_pregrasp_still_requires_checked_transfer(monkeypatch):
    from dataclasses import replace

    _, grip = next(ap._regrasps(np.eye(4)))
    seed = tuple(float(k) / 10 for k in range(10))
    candidate = replace(grip, pregrasp_seed=seed)
    assert ap._as_plan(candidate)["pregrasp_seed"] == list(seed)
    assert "pregrasp_seed" not in ap._as_plan(grip)
    preview = ap._Preview.__new__(ap._Preview)
    preview.failure = SimpleNamespace(details={"reason": "goal_in_collision"})

    def refuse(target, *, holding):
        assert preview.transit_seed == seed and not holding
        np.testing.assert_array_equal(target, grip.targets["pregrasp"])
        return False

    monkeypatch.setattr(preview, "transit", refuse)
    assert preview.check(candidate, ("pregrasp",), holding=False) == "pregrasp:goal_in_collision"


def test_transit_planner_held_casting_sidewall_self_mask_preserves_support_surface():
    mj = pytest.importorskip("mujoco")
    from cap_harness.tabletop_s2.registry import scene_path
    from cap_harness.tabletop_s2.transit_planner import TransitPlanner

    if not scene_path().is_file():
        pytest.skip("requires station CAD")
    model = mj.MjModel.from_xml_path(str(scene_path()))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key("installed").id)
    mj.mj_kinematics(model, data)
    part_pos = data.body("workpiece").xpos.copy()
    # A noisy stereo point 8 mm radially outside the 47.5 mm rim (local_z = +5 mm)
    # should be masked when holding=True, while a desk surface point 8 mm below
    # the bottom face (local_z = -20.5 mm) must be preserved.
    rim_noise = part_pos + np.array([0.0555, 0.0, 0.005])
    desk_below = part_pos + np.array([0.0, 0.0, -0.0205])
    far_obstacle = part_pos + np.array([0.20, 0.0, 0.02])
    planner = TransitPlanner(model)
    planner.use_observed_scene(np.vstack((rim_noise, desk_below, far_obstacle)), data.qpos, holding=True)
    kept = planner._observed.data
    assert not np.any(np.all(np.isclose(kept, rim_noise), axis=1))
    assert np.any(np.all(np.isclose(kept, desk_below), axis=1))
    assert np.any(np.all(np.isclose(kept, far_obstacle), axis=1))


def test_rotary_confirm_support_relieves_moderate_lateral_preload(monkeypatch):
    from cap_harness.tabletop_s2 import force_assembly as fa

    face = horizontal_pose([0.7, -0.1, 0.9], 0.0)
    axis = face[:3, 2]
    seated = ap.seat_pose(face, "B1")
    start = ap.offset(seated, axis, 0.034)

    class PreloadedRotaryController:
        def __init__(self, adapter):
            self.adapter = adapter
            self.tcp = start.copy()
            self.peak_force_N = 0.0
            self.ticks = 0
            self.recorder = None
            self.lateral_relieved = 0.0

        def tare(self, seconds=0.2):
            self.ticks += 5

        def current_tcp(self):
            return self.tcp.copy()

        def encoder_tcp(self):
            return self.tcp.copy()

        def env_wrench(self, ax):
            gap = float((self.tcp[:3, 3] - face[:3, 3]) @ ax) - HALF_HEIGHT_M
            if gap <= 0.0012:
                # Simulate 4.5 N radial preload that drops as the controller shifts radially.
                lat = max(0.5, 4.5 - 3000.0 * self.lateral_relieved)
                return 6.0, np.array([lat, 0.0, 0.0]), np.zeros(3)
            return 0.0, np.zeros(3), np.zeros(3)

        def step_to_tcp(self, target):
            delta_xy = float(np.linalg.norm(target[:2, 3] - self.tcp[:2, 3]))
            gap = float((self.tcp[:3, 3] - face[:3, 3]) @ axis) - HALF_HEIGHT_M
            if gap <= 0.0015 and delta_xy > 0:
                self.lateral_relieved += delta_xy
            self.tcp = target.copy()
            self.ticks += 1
            return True

        def tick(self):
            self.ticks += 1

        def move_linear(self, target, speed_mps=0.03):
            self.tcp = target.copy()
            return True

    adapter = SimpleNamespace(
        jaw=0.25,
        get_robot_state=lambda: SimpleNamespace(gripper_positions={"primary": adapter.jaw}),
        set_gripper=lambda v: (
            setattr(adapter, "jaw", v) or SimpleNamespace(ok=True, steps_executed=5)
        ),
    )
    monkeypatch.setattr(fa, "ForceLoopController", PreloadedRotaryController)
    res = fa.force_guided_rotary_seat(adapter, face, np.eye(4))
    assert res["ok"] and res["bottomed"] and res["released"], res


def test_measured_start_projects_small_lifter_gravity_droop_within_cap():
    mj = pytest.importorskip("mujoco")
    from cap_harness.tabletop_s2.drivers import FixedRobotDrivers
    from cap_harness.tabletop_s2.kinematics import LIFTER_COMMAND_LIMIT_RAD
    from cap_harness.tabletop_s2.registry import scene_path
    from cap_harness.tabletop_s2.transit_planner import TransitPlanner

    if not scene_path().is_file():
        pytest.skip("requires station CAD")
    model = mj.MjModel.from_xml_path(str(scene_path()))
    driver = object.__new__(FixedRobotDrivers)
    driver.planner = TransitPlanner(model)
    q_ok = np.zeros(10)
    # 0.03 deg gravity droop past 29.5 deg cap (still 0.47 deg below 30 deg hard limit).
    q_ok[7:10] = -(LIFTER_COMMAND_LIMIT_RAD + 0.0005) / 3.0
    corrected = driver._measured_start(q_ok)
    assert corrected is not None
    assert abs(float(np.sum(corrected[7:10]))) <= LIFTER_COMMAND_LIMIT_RAD + 1e-8
    # Large violation (> 4 mrad past cap) must still be rejected.
    q_bad = np.zeros(10)
    q_bad[7:10] = -(LIFTER_COMMAND_LIMIT_RAD + 0.006) / 3.0
    assert driver._measured_start(q_bad) is None


def test_place_on_desk_levels_tilted_rim_and_rejects_flat_early_contact(monkeypatch):
    from cap_harness.tabletop_s2 import force_assembly as fa

    # Case 1: tilted rim touches at gap=3.5 mm with real tipping moment -> levels & releases cleanly.
    measured = horizontal_pose([0, 0, 0.018], 0)
    # Start slightly tilted by 1.5 deg around X.
    from scipy.spatial.transform import Rotation

    measured[:3, :3] = Rotation.from_rotvec([np.radians(1.5), 0.0, 0.0]).as_matrix()
    requests = []

    def step(pose):
        measured[:] = pose
        return True

    def wrench(axis):
        rot = Rotation.from_matrix(measured[:3, :3]).as_rotvec()
        tilt_x = float(rot[0])
        # Rim drop = 47.5 mm * |tilt_x|; contact happens when center_z - rim_drop <= 0.001 m.
        rim_z = float(measured[2, 3]) - 0.0475 * abs(tilt_x)
        if rim_z <= 0.001:
            f_ax = 2.6
            # Restoring moment opposes tilt_x when tilted past 0.15 deg.
            m_x = -0.18 * np.sign(tilt_x) if abs(tilt_x) > np.radians(0.15) else 0.0
            return f_ax, np.zeros(3), np.array([m_x, 0.0, 0.0])
        return 0.0, np.zeros(3), np.zeros(3)

    ctrl = SimpleNamespace(
        current_tcp=measured.copy,
        encoder_tcp=measured.copy,
        step_to_tcp=step,
        env_wrench=wrench,
        tick=lambda: None,
        tare=lambda: None,
        move_linear=lambda pose, speed_mps: step(pose),
    )
    monkeypatch.setattr(fa, "ForceLoopController", lambda adapter: ctrl)
    adapter = SimpleNamespace(
        get_robot_state=lambda: SimpleNamespace(
            gripper_positions={"primary": 1.0 if requests else 0.4}
        ),
        set_gripper=lambda value: requests.append(value)
        or SimpleNamespace(ok=True, steps_executed=1),
    )
    res = fa.place_on_desk(adapter, np.eye(4), np.eye(4))
    assert res["ok"] and res["released"], res
    assert requests == [1.0]


def test_desk_spots_returns_origin_first_and_enforces_fixture_clearances():
    disk = horizontal_pose([0.55, -0.10, 0.81], 120.0)
    rotary = horizontal_pose([0.74, -0.10, 0.90], 45.0)
    spindle = horizontal_pose([0.60, 0.14, 0.89], 35.0)
    spots = list(ap._desk_spots(disk, rotary, spindle))
    assert len(spots) >= 2
    np.testing.assert_allclose(spots[0], disk[:3, 3])
    for pt in spots[1:]:
        assert np.linalg.norm(pt[:2] - rotary[:2, 3]) >= 0.135 - 1e-9
        assert np.linalg.norm(pt[:2] - spindle[:2, 3]) >= 0.175 - 1e-9
        assert abs(pt[2] - disk[2, 3]) < 1e-9
