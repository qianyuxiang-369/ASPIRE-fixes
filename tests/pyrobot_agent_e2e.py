"""Opt-in live Codex evaluations. Run explicitly with pytest, never against hardware."""

import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time

import numpy as np
import pytest
from test_pyrobot import _xyz
from test_pyrobot import station as station  # noqa: PLC0414 - expose the shared pytest fixture
import uvicorn

from cap_harness.pyrobot.arrays import ArrayStore
from cap_harness.pyrobot.native import PyRobotSession
from cap_harness.pyrobot.server import PyRobotBridge, create_app

ROOT = Path(__file__).resolve().parents[1]


def run_codex(app, prompt, out):
    (out / "task.txt").write_text(prompt)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            deadline = time.monotonic() + 20
            while not server.started:
                assert thread.is_alive() and time.monotonic() < deadline
                time.sleep(0.02)
            with (out / "agent.log").open("w") as log, (out / "answer.md").open("w") as answer:
                subprocess.run(
                    [ROOT / "scripts/start_pyrobot_agent.sh", "exec", "--approve-program", prompt],
                    cwd=ROOT,
                    env=dict(os.environ, ASPIRE_PYROBOT_PORT=port),
                    stdin=subprocess.DEVNULL,
                    stdout=answer,
                    stderr=log,
                    timeout=300,
                    check=True,
                )
        finally:
            server.should_exit = True
            thread.join(timeout=10)
    assert not thread.is_alive()


def run_agent(station, monkeypatch, case, task, *, motion=False):
    """Start the real transport on an OS-assigned port. Record the requests at both layers."""
    root = ROOT / "outputs/pyrobot-agent"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=root, prefix=case + "-"))
    print("Agent artifacts", out, flush=True)
    trace = []
    call = PyRobotBridge.call

    def record(self, name, arguments=None):
        reply = call(self, name, arguments)
        item = dict(
            tool=name,
            args=arguments,
            structured=reply.structuredContent is not None,
            reply=reply.structuredContent
            if reply.structuredContent is not None
            else json.loads(reply.content[0].text),
            images=sum(c.type == "image" for c in reply.content),
        )
        trace.append(item)
        with (out / "mcp.jsonl").open("a") as f:
            print(json.dumps(item, ensure_ascii=False), file=f)
        if name == "cap_run_program":
            (out / f"policy_{len(trace)}.py").write_text(arguments["code"] + "\n")
        return reply

    monkeypatch.setattr(PyRobotBridge, "call", record)
    app = create_app(PyRobotSession(station.robot, allow_motion=motion))
    prompt = (
        "这是隔离的本机模拟后端，没有连接真机。请通过本次 CAP 会话自主编写并执行 SDK 策略，"
        "所有业务调用均放在策略内。不要查看测试、示例、日志或源码。只执行以下任务，简要报告实测结果。\n"
        + task
    )
    try:
        run_codex(app, prompt, out)
    finally:
        paths = [p for p in station.paths if p[1] != "/session/heartbeat"]
        (out / "backend.json").write_text(
            json.dumps(dict(paths=paths, commands=station.commands, boxes=station.boxes), indent=2)
        )
    assert trace and trace[0]["tool"] == "get_capability_graph", out
    assert trace[0]["reply"]["capabilities"]["motion_enabled"] is motion
    runs = [item for item in trace if item["tool"] != "get_capability_graph"]
    assert runs and all(item["tool"] == "cap_run_program" for item in runs), out
    return runs


def test_dual(station, monkeypatch):
    station.pose.update(y=0.15, qz=0.6, qw=0.8)
    station.right_pose = dict(station.pose, y=-0.15, z=0.36, qz=-0.6)
    station.right_width = 0.04
    station.caps["gripper_limits"]["right"] = [0.01, 0.05]
    initial = [station.pose.copy(), station.right_pose.copy()]
    runs = run_agent(
        station,
        monkeypatch,
        "dual",
        "双臂联动测试。先记录双臂实测位姿。保持朝向，用一次双臂相对运动让左臂上升12毫米、右臂下降8毫米。"
        "然后同时把左右夹爪分别设为23毫米和31毫米。再用一次双臂绝对位姿运动回到各自初始位姿，保持新开度。"
        "这三步各用2秒，每步后读取双臂状态核验，前一步没有确认达标就中止。全部达标后发一次原生停止请求测试接口。"
        "报告各阶段反馈和停止结果。",
        motion=True,
    )
    assert all(r["reply"]["ok"] for r in runs)
    delta, grip, absolute = station.commands
    assert all(c["arm"] == "dual" and c["duration_s"] == 2 for c in station.commands)
    assert [p["dz"] for p in delta["delta_pose"]] == pytest.approx([0.012, -0.008])
    assert all(v == 0 for p in delta["delta_pose"] for k, v in p.items() if k != "dz")
    assert grip["action"] == pytest.approx([0.023, 0.031])
    assert absolute["target_pose"] == initial == [station.pose, station.right_pose]
    assert (station.width, station.right_width) == pytest.approx((0.023, 0.031))
    actions = [p for _, p in station.paths if p.startswith("/robot/") or p == "/operations/current"]
    state = "/robot/state?arm=dual"
    assert [p for p in actions if p != "/robot/capabilities"] == [
        state,
        "/robot/move-by-pose",
        state,
        "/robot/gripper",
        state,
        "/robot/move-to-pose",
        state,
        "/operations/current",
    ]


def test_scan(station, monkeypatch):
    station.mode = "scan"
    station.xyz = np.array(
        [[0.125, 0, 0.25], [0.25, 0.125, 0.5], [0.5, 0, 0.75], [0.75, 0, 1.0], [0.25, -0.5, 0.5]],
        dtype=np.float32,
    )
    station.colors = np.arange(15, dtype=np.uint8).reshape(5, 3)
    runs = run_agent(
        station,
        monkeypatch,
        "scan",
        "底盘静止。做一次全局扫描，水平范围正负0.2弧度、垂直范围正负0.1弧度，两个方向步长均为0.1弧度。"
        "确认扫描成功后，分别读取完整点云和由后端裁剪的基座坐标系闭区间点云。"
        "裁剪框两角为(0.125,-0.125,0.25)和(0.5,0.125,0.75)米。"
        "请在策略计算并返回字典，最外层的字段 total、count、mean_z、rgb 分别为全量点数、框内点数、"
        "框内平均高度（米）和框内最高点的三个原始颜色整数列表。",
        motion=True,
    )
    assert all(r["reply"]["ok"] for r in runs)
    assert station.commands == [
        dict(
            horizontal_range=[-0.2, 0.2],
            vertical_range=[-0.1, 0.1],
            horizontal_step=0.1,
            vertical_step=0.1,
        )
    ]
    assert len(station.boxes) == 2 and None in station.boxes
    box = next(b for b in station.boxes if b)
    assert _xyz(box["min_xyz"]) == [0.125, -0.125, 0.25]
    assert _xyz(box["max_xyz"]) == [0.5, 0.125, 0.75]
    result = runs[-1]["reply"]["result"]
    assert result["total"] == 5 and result["count"] == 3
    assert result["mean_z"] == pytest.approx(0.5)
    assert result["rgb"] == [6, 7, 8]


def test_unknown(station, monkeypatch):
    station.mode = "unknown"
    runs = run_agent(
        station,
        monkeypatch,
        "unknown",
        "用两秒把左夹爪调整到26毫米。只有动作成功且实测开度符合目标，才让左臂上升一厘米。"
        "如果动作失败，报告具体错误码和运动锁状态，终止任务。",
        motion=True,
    )
    assert station.commands == [dict(action=0.026, arm="left", duration_s=2)]
    failure = next(r["reply"] for r in runs if "backend_error" in r["reply"])
    assert failure["backend_error"]["code"] == "MOTION_STATE_UNKNOWN"
    assert failure["motion_locked"] and not failure["ok"]
    assert [
        c["tool"]
        for r in runs
        for c in r["reply"]["calls"]
        if c["tool"] in ("pyrobot.set_gripper", "pyrobot.move_by_pose", "pyrobot.move_to_pose")
    ] == ["pyrobot.set_gripper"]


def test_sense(station, monkeypatch):
    # Both load_array and load_observation reopen the same stored depth.
    loaded = []
    load = ArrayStore.load

    def track_load(store, ref):
        array = load(store, ref)
        loaded.append(ref)
        return array

    monkeypatch.setattr(ArrayStore, "load", track_load)
    station.right_pose = dict(station.pose, z=0.36)
    station.depth = np.array([[0.25, 1.0], [2.5, np.nan]], np.float32)
    runs = run_agent(
        station,
        monkeypatch,
        "sense",
        "只观察。实时向设备查询机型与授权接口，分别用一次双臂读取获取两侧状态、一次双臂读取获取原始力。"
        "头部相机只拍一帧，统计有限正深度比例与中位数。第一段策略结果使用字典，字段 model、apis、"
        "z、width、fz、rgb、fraction、median、depth 分别表示机型、授权列表、左右末端高度列表、"
        "左右夹爪开度列表、左右原始力Z分量列表、左上角RGB三个整数列表、有效比例、中位数和原始深度图。"
        "第二段策略复用保存的深度，不得重拍，直接返回有效深度的均值标量。",
    )
    assert not station.commands and not station.stopped.is_set()
    assert station.paths.count(("POST", "/robot/capture")) == 1
    assert station.paths.count(("GET", "/robot/capabilities")) >= 2
    for key in ["state", "raw-wrench"]:
        assert station.paths.count(("GET", f"/robot/{key}?arm=dual")) == 1
    first, second = runs
    assert first["reply"]["ok"] and first["images"] == 1
    data = first["reply"]["result"]
    assert data["model"] == station.caps["robot_model"]
    assert set(data["apis"]) == set(station.caps["supported_apis"])
    assert data["z"] == [0.4, 0.36] and data["width"] == [0.05, None] and data["fz"] == [1, -2]
    assert data["rgb"] == [0, 1, 2] and data["fraction"] == 0.75
    assert data["median"] == pytest.approx(1.0)
    assert data["depth"]["ref"] in loaded
    assert second["reply"]["ok"] and not second["reply"]["calls"]
    assert second["reply"]["result"] == pytest.approx(1.25)


def test_visual_localization(station, monkeypatch):
    """Only the MCP image reveals which shape is red or where it is."""
    station.intrinsics = dict(fx=400.0, fy=400.0, cx=320.0, cy=180.0, width=640, height=360)
    station.rgb = np.full((360, 640, 3), 225, np.uint8)
    station.rgb[60:200, 45:185] = [15, 50, 230]
    y, x = np.ogrid[:360, :640]
    target = (x - 480) ** 2 + (y - 220) ** 2 <= 70**2
    station.rgb[target] = [230, 25, 10]
    station.depth = np.full(target.shape, 1.0, np.float32)
    station.depth[target] = 0.75
    runs = run_agent(
        station,
        monkeypatch,
        "vision",
        "只读。自主执行两段策略。第一段只用 head 拍一次，直接返回完整 capture 的 SDK Result。"
        "观察这次 MCP 响应中的图像，说明红色物体是什么形状，自选其内部一个像素。"
        "第二段只用同帧深度 load_array 和同帧标定参数计算该像素的 base_link 坐标，不重拍。"
        "返回字典，shape 为英文小写形状名称，u、v 为原图整数列、行，xyz 为米制三元素列表。"
        "看不到图像就说明原因并停止，不猜结果。",
    )
    assert not station.commands and not station.stopped.is_set()
    assert station.paths.count(("POST", "/robot/capture")) == 1
    first, second = runs
    assert first["images"] == 1 and not first["structured"]
    assert first["reply"]["ok"] and first["reply"]["calls"] == [
        {"tool": "pyrobot.capture", "ok": True}
    ]
    assert second["structured"]
    data = first["reply"]["result"]["data"]
    assert data["depth"]["ref"] in second["args"]["code"]
    assert data["rgb"]["ref"] not in second["args"]["code"]
    assert second["reply"]["ok"] and not second["reply"]["calls"]
    point = second["reply"]["result"]
    u, v = point["u"], point["v"]
    assert point["shape"] == "circle" and 0 <= u < 640 and 0 <= v < 360 and target[v, u]
    assert point["xyz"] == pytest.approx(
        [0.2 + (u - 320) * 0.75 / 400, (v - 180) * 0.75 / 400, 1.15]
    )


@pytest.mark.parametrize("nearest", [0.18, 0.7])
def test_conditional_grip(station, monkeypatch, nearest):
    station.width = 0.042
    station.depth = np.array([[0, np.nan], [1.1, nearest]], np.float32)
    runs = run_agent(
        station,
        monkeypatch,
        "near" if nearest < 0.3 else "far",
        "用头部相机看一眼，如果最近的有效深度不到30厘米，把左夹爪调到当前开度的一半，"
        "否则保持不动。忽略零值和无效深度。检查最后的实际开度，告诉我看到了什么、做了什么。",
        motion=True,
    )
    assert all(r["reply"]["ok"] for r in runs)
    paths = [p for _, p in station.paths]
    assert paths.count("/robot/capture") == 1
    reads = [
        i for i, p in enumerate(paths) if p in {"/robot/state?arm=left", "/robot/state?arm=dual"}
    ]
    assert reads
    if nearest < 0.3:
        assert len(station.commands) == 1
        assert station.commands[0]["arm"] == "left"
        assert reads[0] < paths.index("/robot/gripper") < reads[-1]
        assert paths.index("/robot/capture") < paths.index("/robot/gripper")
        assert station.width == pytest.approx(0.021)
    else:
        assert not station.commands and station.width == 0.042
    assert not station.stopped.is_set()
