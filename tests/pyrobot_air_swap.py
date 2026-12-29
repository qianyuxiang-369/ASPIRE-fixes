"""Opt-in SDK contract checks with the vendor's local MuJoCo and FakeRobot."""

import asyncio
from contextlib import closing, contextmanager
import json
import runpy

from aiohttp.test_utils import TestServer
import numpy as np
from pyrobot_backend import DeploymentConfig, create_app
from pyrobot_backend.robot_actions import hand_endpoints
from pyrobot_sdk import Robot
import pytest
import simulate  # SDK examples/G1-air-swap on PYTHONPATH

from cap_harness.pyrobot.native import PyRobotSession
from cap_harness.pyrobot.server import PyRobotBridge


@contextmanager
def bridge(url, tmp_path):
    with Robot(url) as client:
        api = PyRobotBridge(PyRobotSession(client, allow_motion=True), log_dir=tmp_path / "logs")
        with closing(api.arrays):
            yield api


def test_mujoco_waypoint_feedback(monkeypatch, tmp_path):
    """Reuse the official isolated launcher, substituting only its test client."""
    expected = json.loads((simulate.ROOT / "sdk-simulation.json").read_text())
    plan = simulate.PLAN
    arm = plan["arm"]
    actions = {e["after_waypoint"]: e["action"] for e in plan["hand_events"]}

    def replay(url, model, initial):
        with bridge(url, tmp_path) as api:
            assert "move_joint_trajectory" not in api.session.available()
            for i, q in enumerate(plan["waypoints"]):
                initial.update(zip(model.arm_joints[arm], q, strict=True))
                target = model.fk(arm, initial)
                pose = [float(x) for x in (*target["xyz"], *target["quat"])]
                code = f"pyrobot.move_to_pose(Pose6D{tuple(pose)}, 0.05, {arm!r}, joint_reference={q})\n"
                if i in actions:
                    code += f"pyrobot.set_gripper({actions[i]!r}, {arm!r}, 0.12)\n"
                code += f"result = pyrobot.get_state({arm!r}).data"
                out = api.call("cap_run_program", {"code": code}).structuredContent
                assert out["ok"], (i, out)
                state = out["result"]
                np.testing.assert_allclose(state["joint_positions"], q, atol=0.001, rtol=0)
                assert state["opening_ratio"] == pytest.approx(expected["rows"][i]["opening_ratio"])
            feedback = api.call("cap_sdk__get_state", {"arm": "right"}).structuredContent
            assert feedback["ok"]
            right = feedback["result"]["data"]["joint_positions"]
            np.testing.assert_allclose(right, plan["right_reference_pose_rad"], atol=0.001, rtol=0)

    monkeypatch.setattr(simulate, "run", replay)
    asyncio.run(simulate.main())


def test_trajectory_is_one_backend_operation(tmp_path):
    """The stock simulator doesn't stream trajectories. Check dispatch on FakeRobot."""
    folder = simulate.FOLDER
    fixtures = runpy.run_path(str(folder.parents[2] / "tests/conftest.py"))
    fake = fixtures["FakeRobot"]()
    app = create_app(
        DeploymentConfig(folder / "profile.json", folder / "model.urdf", tmp_path), robot=fake
    )
    op = app[simulate.OPERATIONS_KEY]
    op.kinematic_solver = None
    op.profile["sdk"].update(json.loads((folder / "sdk-deployment.json").read_text()))
    fake.state_envelope = fixtures["motor_state_envelope"](op.profile)
    args = {k: simulate.PLAN[k] for k in ("arm", "waypoints", "segment_durations_s", "hand_events")}

    def submit(url):
        with bridge(url, tmp_path) as api:
            kwargs = ",".join(
                f"{k}={json.dumps(v, separators=(',', ':'))}" for k, v in args.items()
            )
            code = f"result = pyrobot.move_joint_trajectory({kwargs})"
            result = api.call("cap_run_program", {"code": code}).structuredContent
            assert result["ok"], result
            assert result["calls"] == [{"tool": "pyrobot.move_joint_trajectory", "ok": True}]
            # The SDK Arm annotation includes dual, but this operation is single-arm.
            for invalid in (dict(args, segment_durations_s=[]), dict(args, arm="dual")):
                rejected = api.call("cap_sdk__move_joint_trajectory", invalid).structuredContent
                assert (
                    not rejected["ok"] and rejected["backend_error"]["code"] == "INVALID_ARGUMENT"
                )

    async def run():
        async with TestServer(app) as server:
            await asyncio.to_thread(submit, str(server.make_url("/")).rstrip("/"))

    asyncio.run(run())
    [body] = [call[1] for call in fake.calls if call[0] == "g1_joint_trajectory"]
    assert op.sdk_session is None
    assert body["left_arm"]["values"] == args["waypoints"]
    assert body["segment_durations_s"] == args["segment_durations_s"]
    closed, opened = hand_endpoints(op.profile, args["arm"])
    for sent, event in zip(body["hand_events"], args["hand_events"], strict=True):
        assert sent["after_waypoint"] == event["after_waypoint"]
        assert sent["duration_s"] == event["duration_s"]
        target = opened if event["action"] == "open" else closed
        np.testing.assert_allclose(sent["targets"][args["arm"]], target)
