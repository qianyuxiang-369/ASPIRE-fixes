"""Opt-in integration tests. Only the local kinematics service is required."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import time

from aiohttp.test_utils import TestServer
import numpy as np
from pyrobot_sdk import DeltaPose6D, Robot
import pytest
from scipy.spatial.transform import Rotation

from . import sdk_example
from .evaluate_swap import episode
from .sdk_example import BLACK, RED, checked, run
from .serve import application

PORT = int(os.getenv("G1_SOLVER_PORT", "18093"))


def test_device(tmp_path):
    def check(url):
        with Robot(url) as client:
            caps = checked(client.get_capabilities())
            assert set(caps.supported_apis) == {
                "get_state",
                "get_capabilities",
                "set_gripper",
                "stop",
                "move_by_pose",
                "move_to_pose",
                "capture",
            }
            left, right = checked(client.get_state("dual"))
            assert left.opening_ratio == 1 and right.opening_ratio is None
            assert not client.set_gripper("close", "right").success
            assert not client.set_gripper("close", "dual").success
            assert checked(client.get_state("left")).opening_ratio == 1
            assert {c.name for c in caps.cameras} == {"head", "left_wrist", "right_wrist"}
            for width in (0, 0.5, 1):
                checked(client.set_gripper({"opening_ratio": width}, "left", 0.3))
                state = checked(client.get_state("left"))
                assert state.opening_ratio == pytest.approx(width)
            for camera in caps.cameras:
                obs = checked(client.capture(camera.name))
                k = obs.intrinsics
                assert obs.depth.shape == (k.height, k.width) == obs.rgb.shape[:2]
                assert obs.camera_pose and obs.depth.dtype == np.float32
                assert np.nanmin(obs.depth) > 0
                if camera.name == "head":
                    p = obs.camera_pose
                    rot = Rotation.from_quat([p.qx, p.qy, p.qz, p.qw])
                    for point in (RED, BLACK):
                        x, y, z = rot.inv().apply(np.subtract(point, [p.x, p.y, p.z]))
                        u, v = round(k.fx * x / z + k.cx), round(k.fy * y / z + k.cy)
                        assert 0 <= u < k.width and 0 <= v < k.height
                        assert 0 < z - obs.depth[v, u] < 0.06
            checked(client.move_by_pose(DeltaPose6D(dz=0.02), 0.5, "left"))
            assert checked(client.get_state("left")).ee_pose.z == pytest.approx(
                left.ee_pose.z + 0.02, abs=0.0002
            )
            checked(client.move_to_pose(left.ee_pose, 0.5, "left"))
            assert checked(client.get_state("left")).ee_pose.z == pytest.approx(
                left.ee_pose.z, abs=0.0002
            )
            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(client.set_gripper, "close", "left", 100.0)
                deadline = time.monotonic() + 5
                while checked(client.get_state("left")).opening_ratio == 1:
                    assert time.monotonic() < deadline
                checked(client.stop())
                assert pending.result(timeout=5).error.code == "CANCELLED"
        with Robot(url) as client:
            assert checked(client.get_state("left")).opening_ratio > 0

    async def test():
        async with TestServer(application(tmp_path, PORT)) as server:
            await asyncio.to_thread(check, str(server.make_url("")).rstrip("/"))

    asyncio.run(test())


@pytest.mark.parametrize("task", ["lift", "transfer", "swap"])
def test_policy(tmp_path, task):
    def execute(url):
        with Robot(url) as client:
            run(client, task)

    result = asyncio.run(episode(tmp_path, PORT, task, execute))
    assert result["success"], result
    assert result["lifts"] == (["red", "black", "red"] if task == "swap" else ["red"])
    assert result["max_slip_m"] < 0.004


def test_idle_cannot_pass(tmp_path):
    result = asyncio.run(episode(tmp_path, PORT, "lift", lambda _url: None))
    assert not result["success"]


def test_wrong_destination_cannot_change_score(tmp_path, monkeypatch):
    # A policy which puts the red can back is a lift, not a transfer.
    monkeypatch.setattr(sdk_example, "BUFFER", RED)

    def execute(url):
        with Robot(url) as client:
            run(client, "transfer")

    result = asyncio.run(episode(tmp_path, PORT, "transfer", execute))
    assert result["lifts"] == ["red"] and result["released"]
    assert result["errors_m"]["red"] == pytest.approx(0.12, abs=0.001)
    assert not result["success"]


def test_seed_rebuilds_same_physics_and_keeps_destination_on_cabinet():
    from .evaluate_swap import Evaluation
    from .scenes import Scene

    base, first, repeat = (Scene(seed=s) for s in (0, 51, 51))
    assert first.condition == repeat.condition
    np.testing.assert_array_equal(first.data.qpos, repeat.data.qpos)
    assert not np.array_equal(first.data.qpos, base.data.qpos)
    offset = first.data.geom("top").xpos - base.data.geom("top").xpos
    np.testing.assert_allclose(offset[:2], first.condition["cabinet_xy"])
    score = Evaluation(first, "transfer")
    score.observe(first)
    assert score.support == {"red", "black"}
    np.testing.assert_allclose(score.goal["red"], Evaluation(base, "transfer").goal["red"] + offset)
    np.testing.assert_allclose(
        first.model.body("red").mass, base.model.body("red").mass * first.condition["mass_scale"]
    )
    np.testing.assert_allclose(
        first.model.geom("red_contact").friction[0],
        base.model.geom("red_contact").friction[0] * first.condition["friction_scale"],
    )


def test_motion_budget_excludes_evaluation():
    from .evaluate_swap import Evaluation
    from .scenes import Scene

    robot = Scene(seed=0)
    robot.max_steps = 3
    result = asyncio.run(robot.interpolate(robot.data.qpos.copy(), 0.1))
    assert not result["result"] and robot.truncated
    score = Evaluation(robot, "lift")
    robot.on_step = score.observe
    assert not score.finish(robot)["success"]
    assert robot.motion_steps == 3
