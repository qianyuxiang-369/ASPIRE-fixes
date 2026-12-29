"""Opt-in live Luna tests against the vendor's S2 and G1 FakeRobot, never hardware."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from pyrobot_agent_e2e import ROOT, run_codex
import pyrobot_sdk as sdk
import pytest

from cap_harness.pyrobot.native import PyRobotSession
from cap_harness.pyrobot.server import create_app

BACKEND = Path(os.getenv("PYROBOT_REPOS", ROOT / ".venv-pyrobot/repos")) / "pyrobotool_backend"
PYTHON = ROOT / ".venv-pyrobot-backend/bin/python"

TASK = """这是本机隔离的官方 FakeRobot 测试，未连接真机。只通过本会话的能力图和 cap_run_program
自主编写并执行 Python SDK 策略，不读源码、测试或日志。假设备记录调用，状态、力及 IK/FK 是固定值，
按每次 SDK success 判断接口是否跑通，不要求读数变化，不声称物理到位。逐次检查，失败保留错误并停止，不重试。
先在策略内实时查询 SDK 能力（能力图不能替代本次调用），读双臂状态和双臂原始六维力，拍 head，计算平均深度，返回这些读数及原始 RGB-D。
用刚读到的两臂位姿做一次双臂绝对运动（2 秒），再让左臂沿基座 X 正方向相对移动 1 厘米（1 秒）。
仅在能力明确支持 set_gripper 时设左夹爪开度 23 毫米（1 秒），不支持则跳过。
使用 left_wrist 主动观测一次，相机目标在基座原点、单位四元数，时长 1 秒，返回原始 RGB-D。
做一次默认全局扫描，成功后取全量场景点云并返回点数与原始点云。最后在策略中调用一次空闲 stop。
可以分多段策略执行。简要汇报机型、各项实测结果及跳过项。"""


@contextmanager
def fake_backend(model, out):
    cmd = [
        PYTHON,
        "-I",
        "-B",
        Path(__file__).with_name("pyrobot_official_backend.py").resolve(),
        BACKEND,
        model,
        out,
    ]
    with (
        (out / "backend.log").open("w") as log,
        subprocess.Popen(
            cmd,
            cwd=out,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
        ) as proc,
    ):
        try:
            deadline = time.monotonic() + 60
            while not (out / "port").exists():
                assert proc.poll() is None and time.monotonic() < deadline, out
                time.sleep(0.05)
            port = int((out / "port").read_text())
            yield f"http://127.0.0.1:{port}"
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise
        assert proc.returncode == 0, out


def test_g1_reference_and_hand_permissions(tmp_path):
    """No model required. Exercise the fixture's fixed IK and arm-only permissions."""
    with fake_backend("agibot_g1", tmp_path) as url, sdk.Robot(url) as robot:
        pose = robot.get_state("left").data.ee_pose
        assert robot.move_to_pose(pose, 1, "left", joint_reference=[0.0] * 7).success
        mismatch = robot.move_to_pose(pose, 1, "left", joint_reference=[0.01] * 7)
        assert mismatch.error.code == "IK_UNREACHABLE"
        event = dict(after_waypoint=0, arm="left", action="close", duration_s=1.0)
        denied = robot.move_joint_trajectory([[0.0] * 7], [1], "left", hand_events=[event])
        assert denied.error.code == "UNSUPPORTED_CAPABILITY"


@pytest.mark.parametrize("model", ["ubt_cruzr_s2", "agibot_g1"])
def test_official_backend(model, monkeypatch):
    root = ROOT / "outputs/pyrobot-agent"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=root, prefix=f"official-{model}-"))
    print("Agent artifacts", out, flush=True)
    monkeypatch.setenv("ASPIRE_PYROBOT_PROVIDER", "codex")
    with fake_backend(model, out) as url, sdk.Robot(url) as robot:
        session = PyRobotSession(robot, expected_model=model, allow_motion=True)
        run_codex(create_app(session, log_dir=out / "run"), TASK, out)
    assert "model: gpt-6-luna" in (out / "agent.log").read_text().splitlines()
    verify_run(out, model)


def verify_run(out, model):
    """Cross-check the saved policies, SDK trace, HTTP requests and FakeRobot effects."""
    report = json.loads((out / "backend.json").read_text())
    assert report["model"] == model and report["session_released"]
    requests = report["requests"]
    assert all(200 <= req["status"] < 300 for req in requests)
    assert any(r["method"] == "DELETE" and r["path"] == "/api/v1/session" for r in requests)
    run = next((out / "run").iterdir())
    caps = json.loads((run / "session.json").read_text())["capabilities"]
    assert caps["robot_model"] == model and not caps["g1_mujoco"]
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    assert events[0]["tool"] == "get_capability_graph"
    assert all(e["ok"] and not e["motion_locked"] and not e["preview_error"] for e in events)
    assert all(
        e["tool"] == "cap_run_program" and (run / e["policy_file"]).is_file() for e in events[1:]
    )
    calls = [c["tool"].removeprefix("pyrobot.") for e in events for c in e["calls"] or []]
    # The vendor fixture lists all routes even on S2. This task tests pose control.
    assert set(calls) == set(caps["supported_apis"]) - {"move_joint_trajectory"}
    assert calls[-1] == "stop"
    motions = [r for r in requests if r["status"] == 202]
    s2 = model == "ubt_cruzr_s2"
    assert [r["path"].split("/")[-1] for r in motions] == [
        "move-to-pose",
        "move-by-pose",
        *(["gripper"] if s2 else []),
        "observe-area",
        "global-scan",
    ]
    assert motions[0]["body"]["arm"] == "dual"
    relative = motions[1]["body"]
    assert relative["arm"] == "left" and relative["delta_pose"]["dx"] == 0.01
    assert motions[-2]["body"]["camera"] == "left_wrist"
    assert any(c[0] == "trajectory" for c in report["fake_calls"])
    grippers = [c for c in report["fake_calls"] if c[0] == "gripper"]
    assert grippers == ([["gripper", {"left": 0.023}, 1.0]] if s2 else [])

    arrays = [np.load(p, allow_pickle=False) for p in (run / "arrays").glob("*.npy")]
    depths = [a for a in arrays if a.shape == (4, 4)]
    assert len(depths) == 2 and all(a.dtype == np.float32 and np.all(a == 1) for a in depths)
    assert sum(a.shape == (4, 4, 3) and a.dtype == np.uint8 for a in arrays) == 2
    assert any(a.shape == (16, 3) and a.dtype == np.float32 for a in arrays)
    assert any(a.shape == (16, 3) and a.dtype == np.uint8 for a in arrays)
