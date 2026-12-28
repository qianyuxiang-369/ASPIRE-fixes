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
    repos = Path(os.getenv("PYROBOT_REPOS", ROOT / "third_party/机器人统一接口/repos"))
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
