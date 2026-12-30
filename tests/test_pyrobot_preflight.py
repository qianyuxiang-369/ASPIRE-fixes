"""Local solver checks. No robot service or SDK session is created."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def preflight(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "experiments/pyrobot"))
    import preflight

    return preflight


@pytest.fixture
def service(monkeypatch, preflight):
    repos = Path(os.getenv("PYROBOT_REPOS", ROOT / ".venv-pyrobot/repos"))
    profile = repos / "pyrobotool_backend/configs/robots/agibot_g1/profile.json"
    if not profile.is_file():
        pytest.skip("local G1 model not installed")
    # Keep the Backend’s bundled robo_rosbridge ahead of the solver checkout.
    monkeypatch.setattr(sys, "path", [*sys.path, str(repos / "rosbridge")])
    pytest.importorskip("kinematic_solver.service")
    return preflight.solver(profile)


def sdk_pose(service, arm, q):
    pose = service.backend.fk(arm, q)
    return dict(zip(("x", "y", "z", "qx", "qy", "qz", "qw"), pose["xyz"] + pose["quat"]))


@pytest.mark.parametrize("side", ["left", "right"])
def test_nominal_context(preflight, service, side):
    q = dict.fromkeys(service.model.required_for(side), 0.0)
    state = dict(ee_pose=sdk_pose(service, side, q), joint_positions=[0.0] * 7)
    assert preflight.nominal_context(service, side, state)[1]["matches_planner"]
    state["ee_pose"]["z"] += 0.10
    _, error = preflight.nominal_context(service, side, state)
    assert not error["matches_planner"]
    assert error["position_error_m"] == pytest.approx(0.10)


@pytest.mark.parametrize("side", ["left", "right"])
def test_planning_only_returns_complete_references(service, side):
    pytest.importorskip("mujoco")
    import numpy as np
    from plan import Arm

    arm = Arm(service, side)
    inset = Arm(service, side, 0.03)
    np.testing.assert_allclose(inset.lo, arm.lo + 0.03)
    np.testing.assert_allclose(inset.hi, arm.hi - 0.03)
    with pytest.raises(ValueError, match="requested margin"):
        inset.initialize(dict(joint_positions=arm.hi))
    for value in (-1, 10):
        with pytest.raises(ValueError, match="joint_margin_rad"):
            Arm(service, side, value)
    q = dict.fromkeys(service.model.required_for(side), 0.0)
    initial = (arm.lo + arm.hi) / 2
    q.update(zip(arm.names, initial))
    state = dict(ee_pose=sdk_pose(service, side, q), joint_positions=initial.tolist())
    first = list(state["ee_pose"].values())
    second = list(sdk_pose(service, side, {**q, arm.names[-1]: 0.1}).values())
    rejected = [10, 0, 0, 0, 0, 0, 1]
    result = arm.plan(state, [[first, rejected], [first, second]])
    assert result["candidate"] == 1
    assert result["diagnostics"]["rejected_at"] == {1: 1}
    assert len(result["waypoints"]) == 2
    assert result["segments"] == [[q] for q in result["waypoints"]]
    for angles, pose in zip(result["waypoints"], (first, second)):
        q.update(zip(arm.names, angles))
        cmd = dict(xyz=pose[:3], quat=pose[3:])
        solution = service.backend.ik(side, cmd, q)["joints"]
        assert max(abs(q[n] - solution[n]) for n in arm.names) < 0.001
        assert np.allclose(list(sdk_pose(service, side, q).values())[:3], pose[:3], atol=0.0005)
    failed = arm.plan(state, [[first, rejected]])
    assert failed["waypoints"] == []
    assert failed["diagnostics"]["exhausted"] == {
        "ik_rejections": {"tcp_position_beyond_reach": 1},
        "blocked_candidates": 0,
    }
    assert "exhausted" not in result["diagnostics"]
    # Each path alone fails. Switching branches must be explicit and preserve tool X.
    options = [[first, rejected], [rejected, first]]
    assert arm.plan(state, options)["candidate"] is None
    combined = arm.plan(state, options, swivel=True)
    assert combined["diagnostics"]["indices"] == [0, 1]
    assert combined["diagnostics"]["reachable"] == [1, 1]
    mismatch = arm.plan(state, [[first, rejected], [rejected, second]], swivel=True)
    assert mismatch["candidate"] is None
    assert mismatch["diagnostics"]["exhausted"]["reason"] == "no_compatible_predecessor"
    state["ee_pose"]["z"] += 0.02
    with pytest.raises(ValueError, match="incompatible"):
        arm.plan(state, [[first]])


@pytest.fixture
def assets():
    pytest.importorskip("mujoco")
    assets = (
        Path(os.getenv("PYROBOT_REPOS", ROOT / ".venv-pyrobot/repos"))
        / "pyrobot-sdk/examples/G1-swap"
    )
    if not (assets / "robot.xml").is_file():
        pytest.skip("local G1 robot not installed")
    return assets


def test_gpu_route_precheck_and_budget(service, monkeypatch):
    pytest.importorskip("mujoco")
    import plan

    arm = plan.Arm(service, "left")
    q = dict.fromkeys(service.model.required_for(arm.side), 0.0)
    q.update(zip(arm.names, (arm.lo + arm.hi) / 2))
    pose = sdk_pose(service, arm.side, q)
    state = dict(ee_pose=pose, joint_positions=[q[k] for k in arm.names])
    v = list(pose.values())
    far = [8, *v[1:]]
    todo = [[v, far], [v, v], [far, far], [v, v]]
    log = []

    def mock(*args):
        log.append(args)
        return dict(candidate=0 if len(log) == 2 else None, diagnostics={})

    monkeypatch.setattr(plan, "_gpu_route", mock)
    result = plan.gpu_path(arm, dict(state=state, paths=todo), None)
    assert result["candidate"] == 3
    assert result["diagnostics"]["attempted"] == [1, 3]
    assert result["diagnostics"]["first_bound"]["segment"] == 1
    result = plan.gpu_path(arm, dict(state=state, paths=[[v] * 4] * 6), None)
    assert result["candidate"] is None and result["segments"] == []
    assert result["diagnostics"]["resume_index"] == 2
    assert len(log) == 4


def test_measured_robot_and_payload(service, assets, monkeypatch):
    import json

    from clearance import Clearance
    from g1_model import measured_joints
    import mujoco as mj
    import numpy as np
    from plan import Arm
    from scipy.spatial.transform import Rotation

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    arm = Arm(service, "left")
    states = {}
    for side, names in service.model.arm_joints.items():
        q = Arm(service, side)
        joints = (q.lo + q.hi) / 2
        states[side] = dict(
            ee_pose=sdk_pose(service, side, dict(zip(names, joints))), joint_positions=joints
        )
    calibration = json.loads(
        (Path(service.model.urdf_path).parent / "camera_calibration.json").read_text()
    )["head"]
    arm.d.joint("joint_head_yaw").qpos[0] = 0.31
    mj.mj_kinematics(arm.m, arm.d)
    body = arm.d.body(calibration["mount"])
    r = body.xmat.reshape(3, 3)
    head = dict(
        zip(
            ("x", "y", "z", "qx", "qy", "qz", "qw"),
            np.r_[
                body.xpos + r @ calibration["translation_vector"],
                Rotation.from_matrix(r @ calibration["rotation_matrix"]).as_quat(),
            ],
        )
    )
    with pytest.raises(ValueError, match="Inconsistent"):
        measured_joints(arm, states, {**head, "z": head["z"] + 0.02})
    arm.posture = measured_joints(arm, states, head)
    assert arm.posture["joint_head_yaw"] == pytest.approx(0.31, abs=1e-6)
    q = states["left"]["joint_positions"]
    p, r = arm.fk(q)
    t = np.eye(4)
    t[:3, 3] = [0.0, 0.15, 0.1]
    center = p + r @ t[:3, 3]
    box = np.r_[center - 0.01, center + 0.01]
    payload = dict(name="part", arm="left", size=[0.03] * 3, tcp_from_box=t.tolist())
    guard = Clearance(assets, arm, [box], opening=0.5, labels=["wall"], payload=payload)
    assert not guard.clear(q, q)
    assert guard.contact == dict(obstacle="wall", link="held:part", fraction=0.0)
    assert Clearance(assets, arm, [box], opening=0.5).clear(q, q)
    assert guard.d.joint("thumb").qpos[0] > 0
    with pytest.raises(ValueError, match="matching arm"):
        Clearance(assets, arm, [box], opening=0.5, payload={**payload, "arm": "right"})


@pytest.mark.parametrize("side", ["left", "right"])
def test_chassis_screen_preserves_free_space_between_parts(service, assets, side):
    from clearance import Clearance
    from plan import Arm

    arm = Arm(service, side)
    guard = Clearance(assets, arm, [])
    q = (arm.lo + arm.hi) / 2
    assert not guard.blocked(q)
    q[:2] = (2.7, -1.8) if side == "left" else (-2.7, 1.8)
    assert not guard.clear(q, q)
    assert guard.contact["obstacle"] == "base_link"


@pytest.mark.parametrize("side", ["left", "right"])
def test_obstacle_between_clear_endpoints(service, assets, side):
    from clearance import Clearance
    import numpy as np
    from plan import Arm

    arm = Arm(service, side)
    mid = (arm.lo + arm.hi) / 2
    start, end = mid.copy(), mid.copy()
    start[0] -= 0.65
    end[0] += 0.65
    x, _ = arm.fk(mid)
    guard = Clearance(assets, arm, [np.r_[x - 0.015, x + 0.015]])
    assert guard.blocked(mid)
    assert not guard.blocked(start) and not guard.blocked(end)
    assert guard.connect(start, end) is None
    assert guard.first_contact["obstacle"] == "obstacle_0"
    assert guard.first_contact["link"]
    assert 0 < guard.first_contact["fraction"] < 1
    via, last = guard.connect(start, end, detour=True)
    assert guard.clear(start, via) and guard.clear(via, last)
    assert np.array_equal(last, end)
    assert guard.connect(start, mid, detour=True) is None
    q = dict.fromkeys(service.model.required_for(side), 0.0)
    q.update(zip(arm.names, start))
    state = dict(ee_pose=sdk_pose(service, side, q), joint_positions=start)
    blocked = list(sdk_pose(service, side, {**q, **dict(zip(arm.names, mid))}).values())
    here = list(state["ee_pose"].values())
    far = [10, 0, 0, 0, 0, 0, 1]
    stats = arm.plan(state, [[blocked, here], [here, far]], guard)["diagnostics"]
    assert stats["first_block"]["segment"] == 0
    assert stats["reachable"] == [1, 0]
    assert stats["exhausted"]["blocked_candidates"] == 0
    assert "example_block" not in stats["exhausted"]
    exhausted = arm.plan(state, [[here, blocked]], guard)["diagnostics"]["exhausted"]
    assert exhausted["blocked_candidates"] == 1
    assert exhausted["example_block"]["segment"] == 1
    assert not exhausted["ik_rejections"]
    phased = Clearance(assets, arm, [], {1: [np.r_[x - 0.015, x + 0.015]]})
    phased.select(0)
    assert phased.clear(start, end)
    phased.select(1)
    assert not phased.clear(start, end)
    phased.select(2)
    assert phased.clear(start, end)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_sequential_ik(preflight, service, monkeypatch, arm):
    q = dict.fromkeys(service.model.required_for(arm), 0.0)
    joint = service.model.arm_joints[arm][0]
    target = sdk_pose(service, arm, {**q, joint: 0.05})
    seeds = []
    solve = service.backend.ik

    def save(side, pose, seed):
        seeds.append(seed.copy())
        return solve(side, pose, seed)

    monkeypatch.setattr(service.backend, "ik", save)
    out = preflight.check_path(service, arm, q, [target, target])
    assert out["status"] == "passed"
    assert seeds[0] == q and q[joint] == 0.0
    assert seeds[1] == {**q, **out["steps"][0]["joints"]}
    assert seeds[1] != seeds[0]


def test_first_unreachable(preflight, service):
    q = dict.fromkeys(service.model.required_for("left"), 0.0)
    target = sdk_pose(service, "left", q)
    out = preflight.check_path(service, "left", q, [target, {**target, "z": 20}, target])
    assert out["status"] == "unreachable" and out["first_rejection"] == 1
    assert len(out["steps"]) == 2
    assert out["steps"][1]["position_error_m"] > service.position_tolerance_m


@pytest.mark.parametrize("arm", ["left", "right"])
def test_public_preflight_distinguishes_limits_without_disclosing_solution(preflight, service, arm):
    names = service.model.arm_joints[arm]
    q = dict.fromkeys(service.model.required_for(arm), 0.0)
    pose = sdk_pose(service, arm, q)
    state = dict(ee_pose=pose, joint_positions=[q[k] for k in names])
    folded = sdk_pose(service, arm, {**q, names[3]: 2.1})
    for target, reason in [
        (folded, "wrist_inside_elbow_limit"),
        ({**pose, "x": 15}, "tcp_position_beyond_reach"),
    ]:
        result = preflight.observed_path(service, arm, state, [pose, target, pose])
        assert result["first_rejection"] == 1
        assert result["steps"][1]["diagnosis"]["reason"] == reason
        assert all("joints" not in step for step in result["steps"])
    with pytest.raises(ValueError, match="nominal fixed"):
        preflight.observed_path(service, arm, dict(state, ee_pose=folded), [pose])


def test_missing_torso_and_empty_path(preflight, service):
    q = dict.fromkeys(service.model.required_for("left"), 0.0)
    assert preflight.check_path(service, "left", q, [])["status"] == "empty"
    del q["joint_body_pitch"]
    with pytest.raises(ValueError, match="joint_body_pitch"):
        preflight.check_path(service, "left", q, [])


def test_sampled_limits_and_speed(preflight, tmp_path):
    urdf = tmp_path / "test.urdf"
    urdf.write_text('<robot><joint name="j"><limit velocity="2"/></joint></robot>')
    model = SimpleNamespace(urdf_path=urdf, arm_joints={"left": ["j"]}, limits=lambda _: (-1, 1))
    out = preflight.trajectory_metrics(model, "left", [0, 0.5, 2], [[0], [1.25], [1]])
    assert out == {"min_margin": -0.25, "at_s": 0.5, "joint": "j", "max_speed_ratio": 1.25}
    with pytest.raises(ValueError, match="increasing"):
        preflight.trajectory_metrics(model, "left", [0, 0], [[0], [0]])
