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


def test_cannot_package_failed_or_replaced_selection(deploy, tmp_path):
    policy, session = tmp_path / "fix_code.py", tmp_path / "session.json"
    policy.write_text("result = 1")
    session.write_text("{}")
    for status, digest in [
        ("failure_sample", deploy.digest(policy.read_bytes())),
        ("development_pass", "other"),
    ]:
        policy.with_name("selection.json").write_text(
            json.dumps(dict(status=status, sha256=digest))
        )
        with pytest.raises(ValueError, match="unchanged development pass"):
            deploy.freeze(policy, session, tmp_path / "package")
    assert not (tmp_path / "package").exists()


def test_trajectory_dependencies(deploy):
    call = "result = pyrobot.move_joint_trajectory([[0.0]*7], [1.0], 'left', hand_events={})"
    arm = ["move_joint_trajectory", "stop"]
    fields = {"move_joint_trajectory": ["hand_events"]}
    assert deploy.dependencies(call.format("None")) == (arm, {})
    assert deploy.dependencies(call.format("[]")) == (arm, fields)
    for events in ("[{'action':'open'}]", "events"):
        assert deploy.dependencies("events = []\n" + call.format(events)) == (
            ["move_joint_trajectory", "set_gripper", "stop"],
            fields,
        )


def _g1_bundle(deploy, station, tmp_path, code):
    station.caps["robot_model"] = "agibot_g1"
    station.caps["supported_apis"].append("move_joint_trajectory")
    target = deploy.snapshot(station.robot)
    session = tmp_path / "session.json"
    session.write_text(json.dumps(target))
    policy = tmp_path / "candidate.py"
    policy.write_text(code)
    bundle = tmp_path / "bundle"
    return bundle, deploy.freeze(policy, session, bundle), target


@pytest.mark.parametrize(
    ("arg", "expected"),
    [
        ("'left'", ["left:opening_ratio"]),
        ("arm='right'", ["right:opening_ratio"]),
        ("'dual'", ["left:opening_ratio", "right:opening_ratio"]),
        ("side", ["left:opening_ratio", "right:opening_ratio"]),
    ],
)
def test_compare_missing_arm_feedback_is_unverified(deploy, station, tmp_path, arg, expected):
    data = "r.data[0]" if arg == "'dual'" else "r.data"
    code = f"side='left'\nr=pyrobot.get_state({arg})\nresult={data}.opening_ratio"
    bundle, _, target = _g1_bundle(deploy, station, tmp_path, code)
    for arm in ("left", "right"):
        target["observations"][f"get_state/{arm}"]["opening_ratio"] = None
    report = deploy.compare(bundle, target)
    assert not report["blocked"] and report["unverified"] == expected
    for field in expected:
        target["observations"]["get_state/" + field.split(":")[0]]["opening_ratio"] = 0.0
    assert not deploy.compare(bundle, target)["unverified"]


def test_interrupted_freeze_leaves_no_partial_package(deploy, station, tmp_path, monkeypatch):
    code = "result = pyrobot.capture('head')"
    original = Path.write_text

    def interrupt(path, *args, **kwargs):
        if path.name == "manifest.json":
            raise OSError("out of space")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", interrupt)
        with pytest.raises(OSError, match="out of space"):
            _g1_bundle(deploy, station, tmp_path, code)
    assert not (tmp_path / "bundle").exists()
    bundle = tmp_path / "bundle"
    manifest = deploy.freeze(tmp_path / "candidate.py", tmp_path / "session.json", bundle)
    assert deploy.verify_bundle(bundle) == manifest
    (bundle / "session.json").write_text("{}")
    with pytest.raises(ValueError, match=r"session\.json"):
        deploy.verify_bundle(bundle)


def test_legacy_trajectory_needs_hand_permission(deploy, station, tmp_path):
    code = (
        "event = {'arm':'left','after_waypoint':0,'action':'open','duration_s':1}\n"
        "result = pyrobot.move_joint_trajectory([[0.0]*7], [1], 'left', hand_events=[event])"
    )
    bundle, manifest, target = _g1_bundle(deploy, station, tmp_path, code)
    target["capabilities"]["supported_apis"].remove("set_gripper")
    target["supported_parameters"] = {"move_joint_trajectory": ["hand_events"]}
    assert deploy.compare(bundle, target)["blocked"] == ["api/set_gripper"]
    del manifest["required_parameters"]
    manifest["required_apis"].remove("set_gripper")
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    assert deploy.compare(bundle, target)["blocked"] == ["api/set_gripper"]
    assert not station.commands


def test_reference_needs_backend_evidence(deploy, station, tmp_path):
    code = "result = pyrobot.move_to_pose(Pose6D(0,0,0,0,0,0,1), 1, 'left', joint_reference={})"
    assert deploy.dependencies(code.format("None"))[1] == {}
    bundle, manifest, target = _g1_bundle(
        deploy, station, tmp_path, "q = [0.0]*7\n" + code.format("q")
    )
    assert manifest["required_parameters"] == {"move_to_pose": ["joint_reference"]}
    reason = "parameter/move_to_pose/joint_reference"
    assert deploy.compare(bundle, target)["unverified"] == [reason]
    del manifest["required_parameters"]  # Existing bundles must also be checked.
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    assert deploy.compare(bundle, target)["unverified"] == [reason]
    target["supported_parameters"] = {"move_to_pose": ["arm", "duration_s", "target_pose"]}
    assert deploy.compare(bundle, target)["blocked"] == [reason]
    target["supported_parameters"]["move_to_pose"].append("joint_reference")
    report = deploy.compare(bundle, target)
    assert not report["blocked"] and not report["unverified"]
    assert not station.commands


def test_source_policy_mismatch(deploy, tmp_path):
    (tmp_path / "policies").mkdir()
    (tmp_path / "policies/0001.py").write_text("result = 0")
    policy = tmp_path / "candidate.py"
    policy.write_text("result = 1")
    with pytest.raises(ValueError, match="logged program"):
        deploy.freeze(policy, tmp_path / "session.json", tmp_path / "bundle")


def test_deployment_requires_vision_evidence(deploy, tmp_path, station):
    source = deploy.snapshot(station.robot)
    session = tmp_path / "session.json"
    session.write_text(json.dumps({**source, "vision": True}))
    policy = tmp_path / "program.py"
    policy.write_text("result = segment_text(pyrobot.capture('head').data,'part')")
    manifest = deploy.freeze(policy, session, tmp_path / "bundle", rgbd=["head"])
    assert manifest["required_vision"] == ["segment_text"]
    assert "vision/segment_text" in deploy.compare(tmp_path / "bundle", source)["unverified"]
    assert not station.commands


def test_use_observed_depth_from_matching_policy_only(deploy, station, tmp_path):
    source = deploy.snapshot(station.robot)
    session = tmp_path / "session.json"
    session.write_text(json.dumps({**source, "vision": True}))
    policy = tmp_path / "program.py"
    policy.write_text("result=measure_surface(pyrobot.capture('head').data,0.9)")
    (tmp_path / "policies").mkdir()
    (tmp_path / "policies/0001.py").write_bytes(policy.read_bytes())
    activity = [
        dict(tool="segment_text", camera="unused"),
        dict(tool="measure_surface", cameras=["head"]),
    ]
    events = [
        dict(policy_file="policies/0001.py", ok=True, activity=activity),
        dict(
            policy_file="policies/0002.py",
            ok=True,
            activity=[dict(tool="mask_to_point_cloud", camera="other")],
        ),
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
    bundle = tmp_path / "bundle"
    assert deploy.freeze(policy, session, bundle)["observed_rgbd"] == ["head"]
    source["capabilities"]["cameras"][0]["depth"] = False
    source.pop("sdk_version")
    result = deploy.compare(bundle, source)
    assert "rgbd/head" in result["blocked"] and "sdk_version" in result["unverified"]
    policy.with_name("selection.json").write_text(
        json.dumps(
            dict(
                status="development_pass",
                contact_flags=1,
                sha256=deploy.digest(policy.read_bytes()),
            )
        )
    )
    with pytest.raises(ValueError, match="contact flags"):
        deploy.freeze(policy, session, tmp_path / "tainted")
    selection = policy.with_name("selection.json")
    record = json.loads(selection.read_text())
    selection.write_text(json.dumps(dict(record, contact_flags=0, author_measurements_ok=False)))
    with pytest.raises(ValueError, match="measurement provenance"):
        deploy.freeze(policy, session, tmp_path / "suspect")


def test_planner_is_a_deployment_dependency(deploy, station, tmp_path, monkeypatch):
    from cap_harness.pyrobot import planning

    station.caps["robot_model"] = "agibot_g1"
    source = deploy.snapshot(station.robot)
    session = tmp_path / "session.json"
    session.write_text(json.dumps({**source, "planning": True}))
    policy = tmp_path / "program.py"
    policy.write_text("result=plan_paths(pyrobot.get_state('left').data,[],'left')")
    manifest = deploy.freeze(policy, session, tmp_path / "bundle")
    assert manifest["required_planning"] == ["plan_paths"]

    def check(states):
        return {arm: {"matches_planner": arm == "right"} for arm in states}

    monkeypatch.setattr(planning, "check_context", check)
    result = deploy.compare(tmp_path / "bundle", source)
    assert "planning/plan_paths" in result["unverified"]
    assert result["planning_context"]["right"]["matches_planner"]
    assert result["blocked"] == ["planning/fixed_torso/left"]
    del source["observations"]["get_state/left"]
    assert "planning/fixed_torso/left" in deploy.compare(tmp_path / "bundle", source)["unverified"]
    assert not station.commands


def test_scene_dependency_uses_measured_context_and_pinned_service(
    deploy, station, tmp_path, monkeypatch
):
    from cap_harness.pyrobot import planning

    station.caps["robot_model"] = "agibot_g1"
    target = deploy.snapshot(station.robot)
    session = tmp_path / "session.json"
    session.write_text(
        json.dumps(
            dict(
                **target,
                scene=True,
                curobo=True,
                grasps=True,
                provider_revisions={"curobo": "v1", "grasps": "unused"},
            )
        )
    )
    policy = tmp_path / "program.py"
    policy.write_text(
        "result=plan_motion(pyrobot.get_state('dual').data,pyrobot.capture('head').data,[],'left',collision_scene({}))"
    )
    bundle = tmp_path / "bundle"
    data = deploy.freeze(policy, session, bundle)
    assert data["required_curobo"] == ["plan_motion"]
    assert data["required_scene"] == ["collision_scene"]
    assert data["provider_revisions"] == {"curobo": "v1"}
    evidence = deploy.compare(bundle, target)
    assert "scene/left_opening_ratio" in evidence["blocked"]
    assert {"curobo/revision", "curobo/plan_motion", "scene/collision_scene"} <= set(
        evidence["unverified"]
    )
    target["observations"]["get_state/left"]["opening_ratio"] = 0.0
    target["provider_revisions"] = {"curobo": "v2"}

    def check(states, *, head_pose):
        assert (
            len(states) == 2 and head_pose == target["observations"]["capture/head"]["camera_pose"]
        )
        return {"joint": 1.25}

    monkeypatch.setattr(planning, "check_context", check)
    result = deploy.compare(bundle, target)
    assert "curobo/revision" in result["blocked"]
    assert result["planning_context"] == {"measured": {"joint": 1.25}}
    del target["observations"]["get_state/right"]
    assert "scene/dual_state_and_head_pose" in deploy.compare(bundle, target)["unverified"]
    assert not station.commands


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
