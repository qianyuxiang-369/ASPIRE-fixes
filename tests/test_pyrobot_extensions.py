"""Interface checks independent of the GPU, task assets and real hardware."""

import json

import pytest

pytest.importorskip("pyrobot_sdk")

import test_pyrobot

from cap_harness.pyrobot import extensions, sdk_policy
from cap_harness.pyrobot.server import PyRobotBridge

station, native = test_pyrobot.station, test_pyrobot.native


@pytest.fixture(autouse=True)
def minimal(monkeypatch):
    for group in extensions.GROUPS:
        monkeypatch.delenv("ASPIRE_PYROBOT_" + group.upper(), raising=False)
    monkeypatch.delenv("ASPIRE_PYROBOT_CUROBO_PORT", raising=False)


def test_group_contract_and_execution(native, monkeypatch, tmp_path):
    code = """a=pyrobot.capture('head').data
c=fuse_clouds([a])
b=obstacle(c, padding=0.001)
s=collision_scene({'item':b})
result=[s.objects['item'].bounds,depth_visibility([a], c.points[:1])]"""

    def graph():
        return native.call("get_capability_graph").structuredContent["sdk_policy"]

    assert not set(extensions.GROUPS).intersection(graph())
    with pytest.raises(ValueError, match="fuse_clouds"):
        sdk_policy.validate_standalone(code)
    assert not test_pyrobot.policy(native, code)["calls"]
    monkeypatch.setenv("ASPIRE_PYROBOT_SCENE", "1")
    assert set(extensions.GROUPS).intersection(graph()) == {"scene"}
    sdk_policy.validate_standalone(code, **extensions.features())
    bridge = PyRobotBridge(native.session, log_dir=tmp_path)
    out = test_pyrobot.policy(bridge, code)
    bridge.arrays.close()
    assert out["ok"] and out["result"][1] == ["surface"]
    event = json.loads((bridge.recorder.root / "events.jsonl").read_text())
    records = [r for r in event["activity"] if r.get("cameras")]
    assert [r["tool"] for r in records] == ["fuse_clouds", "depth_visibility"]
    assert all(r["cameras"] == ["head"] for r in records)


def test_service_features_are_bound_to_session(native, monkeypatch, tmp_path):
    monkeypatch.setenv("ASPIRE_PYROBOT_GRASPS", "1")
    monkeypatch.setenv("CAP_HARNESS_GRASPNET_URL", "http://do-not-record.invalid")
    monkeypatch.setenv("ASPIRE_PYROBOT_GRASPNET_REVISION", "rev")
    monkeypatch.setenv("ASPIRE_PYROBOT_CUROBO_PORT", "1")
    bridge = PyRobotBridge(native.session, log_dir=tmp_path)
    trial = (bridge.recorder.root / "session.json").read_text()
    bridge.arrays.close()
    assert "do-not-record" not in trial
    data = json.loads(trial)
    assert data["provider_revisions"] == {"grasps": "rev"}
    assert set(extensions.descriptions()) == {"scene", "grasps", "curobo"}
    for key, (functions, records) in extensions.catalog(**extensions.features(data)).items():
        entry = extensions.descriptions()[key]
        assert set(entry["functions"]) == set(functions)
        assert entry["records"] == records
    assert not any(extensions.features({}).values())
    assert all(
        k in extensions.provider_env(data)
        for k in ("ASPIRE_PYROBOT_CUROBO_PORT", "CAP_HARNESS_GRASPNET_URL")
    )
    monkeypatch.delenv("ASPIRE_PYROBOT_CUROBO_PORT")
    code = "result=plan_motion([],None,[],'left',collision_scene({}))"
    sdk_policy.validate_standalone(code, **extensions.features(data))
    with pytest.raises(ValueError, match="plan_motion"):
        sdk_policy.validate_standalone(code, **extensions.features())
    with pytest.raises(ValueError):
        sdk_policy.validate_standalone(
            "result=collision_scene({}).__class__", **extensions.features()
        )


def test_simulation_identity_tracks_only_active_providers(monkeypatch):
    from cap_harness.environments import repository_root
    from cap_harness.pyrobot.benchmark import simulation_fingerprint

    if not (repository_root() / ".venv-pyrobot/repos/pyrobotool_backend").is_dir():
        pytest.skip("needs the pinned offline repository data")
    baseline = simulation_fingerprint()
    monkeypatch.setenv("ASPIRE_PYROBOT_CUROBO_REVISION", "old")
    assert simulation_fingerprint() == baseline
    monkeypatch.setenv("ASPIRE_PYROBOT_CUROBO_PORT", "1")
    configured = simulation_fingerprint()
    assert configured != baseline
    monkeypatch.setenv("ASPIRE_PYROBOT_CUROBO_REVISION", "new")
    assert simulation_fingerprint() != configured
    monkeypatch.setenv("ASPIRE_PYROBOT_CUROBO_REVISION", "old")
    monkeypatch.setenv("ASPIRE_PYROBOT_LAYOUT_YAW_DEG", "90")
    assert simulation_fingerprint() != configured
