"""Use the existing loopback SDK fixture. No policy is executed."""

import json
from pathlib import Path

import pytest

pytest.importorskip("pyrobot_sdk")
import test_pyrobot

station = test_pyrobot.station


@pytest.fixture
def deploy(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/pyrobot"))
    import deployment

    return deployment


def test_snapshot_is_read_only(deploy, station):
    result = deploy.snapshot(station.robot)
    samples = result["observations"]
    assert samples["get_state/left"]["gripper_width"] == 0.05
    assert samples["get_raw_wrench/right"]["timestamp"] is None
    assert samples["capture/head"]["rgbd"]
    assert samples["capture/head"]["valid_depth_pixels"] == 2
    assert not result["errors"]
    assert {path for method, path in station.paths if method != "GET"} <= {
        "/session",
        "/session/heartbeat",
        "/robot/capture",
    }
    assert not station.commands
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "code, error",
    [
        ("result = pyrobot.get_station()", "Simulation-only"),
        ("result = load_observation('old')", "previous session"),
        ("result = pyrobot.move_to_pose()", "missing"),
        ("import os\nresult = 1", "unsupported syntax"),
    ],
)
def test_static_preflight(deploy, code, error):
    with pytest.raises((TypeError, ValueError), match=error):
        deploy.dependencies(code)


def test_source_policy_mismatch(deploy, tmp_path):
    (tmp_path / "policies").mkdir()
    (tmp_path / "policies/0001.py").write_text("result = 0")
    policy = tmp_path / "candidate.py"
    policy.write_text("result = 1")
    with pytest.raises(ValueError, match="logged program"):
        deploy.freeze(policy, tmp_path / "session.json", tmp_path / "bundle")


def test_read_errors_are_preserved(deploy, station):
    from pyrobot_sdk import Result, RobotError

    station.robot.capture = lambda _: Result(False, error=RobotError("CAPTURE_FAILED", "timeout"))
    sample = deploy.snapshot(station.robot)
    assert sample["errors"]["capture/head"]["code"] == "CAPTURE_FAILED"
    assert "capture/head" not in sample["observations"]
    assert not station.commands


def test_compare(deploy, station, tmp_path):
    station.caps["cameras"].append(dict(station.caps["cameras"][0], name="backup"))
    target = deploy.snapshot(station.robot)
    session = tmp_path / "session.json"
    session.write_text(json.dumps({"capabilities": target["capabilities"]}))
    policy = tmp_path / "generated.py"
    policy.write_text(
        "s=pyrobot.get_state('dual')\nx=pyrobot.capture('head')\n"
        "result = pyrobot.set_gripper('open','left')\n"
    )
    bundle = tmp_path / "bundle"
    manifest = deploy.freeze(
        policy, session, bundle, rgbd=["head,backup"], state=["left:gripper_width"]
    )
    assert manifest["required_apis"] == ["capture", "get_state", "set_gripper", "stop"]
    assert not station.commands
    with pytest.raises(FileExistsError):
        deploy.freeze(policy, session, bundle)
    declared = deploy.compare(bundle, json.loads(session.read_text()))
    assert "no read-only observations" in declared["unverified"]
    target["capabilities"]["cameras"][0]["depth"] = False
    report = deploy.compare(bundle, target)
    assert report["rgbd_removed"] == ["head"]
    assert not report["blocked"] and not report["unverified"]
    station.depth = None
    station.caps["supported_apis"].remove("set_gripper")
    station.ratios["left"] = 1.0
    report = deploy.compare(bundle, deploy.snapshot(station.robot))
    assert set(report["blocked"]) == {"api/set_gripper", "left:gripper_width", "rgbd/head,backup"}
    (bundle / "policy.py").write_text("result = 1")
    with pytest.raises(ValueError, match="File changed"):
        deploy.compare(bundle, target)
