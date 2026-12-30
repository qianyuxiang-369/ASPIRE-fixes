"""Exercise lossless PyRobot SDK integration over MCP against loopback only."""

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, is_dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import DEFAULT, Mock
from urllib.parse import parse_qs, urlsplit
import urllib.request

import numpy as np
import pytest

sdk = pytest.importorskip("pyrobot_sdk")
pytest.importorskip("mcp")
TestClient = pytest.importorskip("fastapi.testclient").TestClient
msgpack = pytest.importorskip("msgpack")

from cap_harness.pyrobot.native import METHODS, PyRobotSession, binding  # noqa: E402
from cap_harness.pyrobot.server import PyRobotBridge, create_app  # noqa: E402


def _xyz(point):
    return [point[k] for k in "xyz"] if isinstance(point, dict) else point


def _array(arr):
    return {
        "__ndarray__": True,
        "dtype": arr.dtype.str,
        "shape": list(arr.shape),
        "data": arr.tobytes(),
    }


@pytest.fixture
def station():
    arms = ["left", "right"]
    caps = dict(
        robot_model="ubt_cruzr_s2",
        arms=arms,
        joint_names={a: ["j1", "j2"] for a in arms},
        ee_links={a: a + "_pgc" for a in arms},
        end_effectors=dict.fromkeys(arms, "gripper"),
        cameras=[
            dict(name="head", rgb=True, depth=True, active_observation=False, default_distance=None)
        ],
        gripper_limits={"left": [0.01, 0.05]},
        supported_apis=[
            "get_capabilities",
            "start_global_scan",
            "get_scene_point_cloud",
            "get_state",
            "capture",
            "move_to_pose",
            "set_gripper",
            "stop",
            "move_by_pose",
            "get_raw_wrench",
        ],
    )
    s = SimpleNamespace(
        caps=caps,
        commands=[],
        observations={},
        hand_angles={},
        ratios={},
        bootstrap={},
        boxes=[],
        rgb=np.arange(12, dtype=np.uint8).reshape(2, 2, 3),
        intrinsics=dict(fx=10.0, fy=11.0, cx=1.0, cy=1.0, width=2, height=2),
        depth=np.array([[1.0, 2.0], [0.0, np.nan]], np.float32),
        xyz=np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=">f4"),
        colors=np.array([[0, 1, 255], [3, 4, 5]], dtype=np.uint8),
        paths=[],
        width=0.05,
        right_pose=None,
        right_width=None,
        scanned=False,
        stamp=1,
        mode="normal",
        started=threading.Event(),
        stopped=threading.Event(),
        pose=dict(x=0.2, y=0.0, z=0.4, qx=0.0, qy=0.0, qz=0.0, qw=1.0),
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self):
            path = self.path.removeprefix("/api/v1")
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            s.paths.append((self.command, path))
            data = error = None
            binary = False
            if path == "/bootstrap?workbench=1":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(s.bootstrap).encode())
                return
            if path == "/session" and self.command == "POST":
                data = {"session_id": "fake"}
            else:
                assert self.headers["X-Robot-Session"] == "fake"
                if path in ("/session", "/session/heartbeat"):
                    pass
                elif s.mode in ("missing", "expired") or (
                    s.mode == "expire_on_poll" and path.startswith("/operations/")
                ):
                    # robot_api.handle distinguishes status/stop from ordinary requests.
                    operation = path.startswith("/operations/") and not path.endswith("/result")
                    message = "Session expired during operation" if operation else "Session expired"
                    error = dict(
                        code="MOTION_STATE_UNKNOWN" if operation else "ROBOT_NOT_READY",
                        message="No matching session" if s.mode == "missing" else message,
                    )
                elif path == "/robot/capabilities":
                    data = caps
                elif path == "/scene/station" and self.command == "GET":
                    data = getattr(s, "workcell", None)
                    if data is None:
                        error = dict(code="NOT_FOUND", message="No station")
                elif path.startswith("/robot/state?"):
                    if s.mode != "stale":
                        s.stamp += 1
                    data = dict(
                        ee_pose=s.pose,
                        joint_positions=[0.1, 0.2],
                        timestamp=s.stamp,
                        gripper_width=s.width,
                    )
                    right = dict(
                        data,
                        ee_pose=s.right_pose or s.pose,
                        gripper_width=s.right_width,
                        timestamp=s.stamp + 0.25,
                    )
                    for side, sample in zip(arms, (data, right), strict=True):
                        if side in s.ratios:
                            sample.update(gripper_width=None, opening_ratio=s.ratios[side])
                    if path.endswith("arm=dual"):
                        data = [data, right]
                    elif path.endswith("arm=right"):
                        data = right
                elif path.startswith("/robot/raw-wrench?"):
                    data = dict(
                        force=dict(x=0, y=0, z=1),
                        torque=dict(x=0, y=0, z=0),
                        frame_id="ft",
                        timestamp=None,
                    )
                    right = dict(data, frame_id="right_ft", force=dict(x=0, y=0, z=-2))
                    if path.endswith("arm=dual"):
                        data = [data, right]
                    elif path.endswith("arm=right"):
                        data = right
                elif path == "/robot/skillhand" and self.command == "GET":
                    data = s.hand_angles
                elif path == "/robot/capture" or path in s.observations:
                    binary = True
                    request = s.observations.get(path, body)
                    data = dict(
                        camera=request["camera"],
                        timestamp=1,
                        camera_pose=s.pose,
                        intrinsics=s.intrinsics,
                        rgb=_array(s.rgb),
                        depth=None if s.depth is None else _array(s.depth),
                    )
                elif path.startswith("/scene/point-cloud"):
                    binary = True
                    query = parse_qs(urlsplit(path).query)
                    box = json.loads(query["bbox"][0]) if "bbox" in query else None
                    s.boxes.append(box)
                    if s.mode == "no_scene" or (s.mode == "scan" and not s.scanned):
                        error = dict(
                            code="SCENE_NOT_AVAILABLE", message="missing", details={"id": 42}
                        )
                    elif box is not None and (
                        not isinstance(box, dict) or set(box) != {"min_xyz", "max_xyz"}
                    ):
                        error = dict(
                            code="INVALID_ARGUMENT", message="Expected BBox3D(min_xyz, max_xyz)"
                        )
                    else:
                        xyz, colors = s.xyz, s.colors
                        if box is not None:
                            lo, hi = _xyz(box["min_xyz"]), _xyz(box["max_xyz"])
                            inside = np.all((xyz >= lo) & (xyz <= hi), axis=1)
                            xyz = xyz[inside]
                            if colors is not None:
                                colors = colors[inside]
                        data = dict(xyz=_array(xyz), rgb=None if colors is None else _array(colors))
                elif path == "/operations/current":
                    if s.mode == "stop_error":
                        error = dict(
                            code="MOTION_STATE_UNKNOWN", message="unknown", details={"id": 9}
                        )
                    s.stopped.set()
                elif path.startswith("/operations/"):
                    if s.mode == "wait":
                        s.started.set()
                        assert s.stopped.wait(10)
                        error = dict(code="CANCELLED", message="stopped")
                    elif s.mode == "unknown":
                        error = dict(
                            code="MOTION_STATE_UNKNOWN", message="lost", details={"id": "abc"}
                        )
                    else:
                        data = dict(status="succeeded")
                elif path in (
                    "/scene/global-scan",
                    "/robot/observe-area",
                    "/robot/skillhand",
                    "/robot/gripper",
                    "/robot/move-to-pose",
                    "/robot/move-by-pose",
                    "/robot/move-joint-trajectory",
                ):
                    s.commands.append(body)
                    if path == "/robot/observe-area":
                        op = self.headers["X-Operation-Id"]
                        s.observations[f"/operations/{op}/result"] = body
                    elif path == "/robot/skillhand":
                        s.hand_angles.update(body["targets"])
                    elif path == "/robot/gripper":
                        sides = arms if body["arm"] == "dual" else [body["arm"]]
                        actions = body["action"] if body["arm"] == "dual" else [body["action"]]
                        for side, action in zip(sides, actions, strict=True):
                            if s.mode == "skipped":
                                continue
                            if side in s.ratios:
                                s.ratios[side] = (
                                    action["opening_ratio"]
                                    if isinstance(action, dict)
                                    else float(action == "open")
                                )
                            else:
                                width = action
                                if isinstance(action, str):
                                    limits = caps["gripper_limits"].get(side, [0.0, 0.05])
                                    width = limits[1] if action == "open" else limits[0]
                                if side == "left":
                                    s.width = width
                                else:
                                    s.right_width = width
                    elif path == "/scene/global-scan":
                        s.scanned = True
                    elif body["arm"] == "dual":
                        if "target_pose" in body:
                            s.pose, s.right_pose = [dict(p) for p in body["target_pose"]]
                        else:
                            if s.right_pose is None:
                                s.right_pose = dict(s.pose)
                            for pose, delta in zip(
                                (s.pose, s.right_pose), body["delta_pose"], strict=True
                            ):
                                for axis in "xyz":
                                    pose[axis] += delta["d" + axis]
                    elif s.mode != "skipped" and "waypoints" not in body:
                        if body.get("arm") == "right":
                            if "target_pose" in body:
                                s.right_pose = dict(body["target_pose"])
                            else:
                                base = dict(s.right_pose or s.pose)
                                for axis in "xyz":
                                    base[axis] += body["delta_pose"]["d" + axis]
                                s.right_pose = base
                        elif "target_pose" in body:
                            s.pose = body["target_pose"]
                        else:
                            for axis in "xyz":
                                s.pose[axis] += body["delta_pose"]["d" + axis]
                    data = dict(operation_id=self.headers["X-Operation-Id"])
                else:
                    raise AssertionError(path)
            doc = dict(success=error is None, data=data, error=error)
            payload = msgpack.packb(doc) if binary else json.dumps(doc).encode()
            self.send_response(200)
            self.send_header(
                "Content-Type", "application/msgpack" if binary else "application/json"
            )
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_POST = do_DELETE = respond

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            s.url = f"http://127.0.0.1:{server.server_port}"
            with sdk.Robot(s.url) as robot:
                s.robot = robot
                yield s
            assert s.paths.count(("POST", "/session")) == s.paths.count(("DELETE", "/session")) == 1
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def native(station):
    bridge = PyRobotBridge(PyRobotSession(station.robot, allow_motion=True))
    yield bridge
    bridge.arrays.close()


def policy(bridge, code):
    return bridge.call("cap_run_program", {"code": code}).structuredContent


def assert_array(bridge, desc, actual):
    assert desc["shape"] == list(actual.shape) and desc["dtype"] == actual.dtype.str
    assert desc["order"] == "C" and desc["nbytes"] == actual.nbytes
    offset = 0
    raw = b""
    while offset is not None:
        response = bridge.call("cap_read_array", dict(ref=desc["ref"], offset=offset, length=7))
        assert not response.isError, response
        chunk = response.structuredContent["result"]
        raw += base64.b64decode(chunk["base64"])
        offset = chunk["next_offset"]
    assert raw == actual.tobytes()


def test_all_sdk_methods_and_permissions(station, native):
    public = {
        n
        for n, _ in inspect.getmembers(sdk.Robot, inspect.isfunction)
        if not n.startswith("_") and n != "close"
    }
    graph = native.call("get_capability_graph").structuredContent
    assert set(METHODS) == public
    for name in public:
        signature = inspect.signature(getattr(sdk.Robot, name))
        assert binding(name)[0] == signature.replace(
            parameters=list(signature.parameters.values())[1:]
        )
    # A backend with the original 10 methods does not acquire new permissions on upgrade.
    assert set(graph["sdk_policy"]["methods"]) == public - {
        "get_station",
        "get_skillhand",
        "set_skillhand",
        "observe_area",
        "move_joint_trajectory",
    }
    assert all("cap_sdk__" + n in graph["tools"] for n in station.caps["supported_apis"])
    assert graph["capabilities"]["sdk_version"] == "0.1.0"
    assert graph["capabilities"]["motion_enabled"]
    # No redundant CAP compatibility tools should exist.
    for removed in (
        "cap_move_to_pose",
        "cap_set_gripper",
        "cap_get_robot_state",
        "cap_get_observation",
        "cap_stop",
        "cap_pyrobot__get_capabilities",
        "cap_pyrobot__get_raw_wrench",
        "cap_pyrobot__move_by_pose",
    ):
        assert removed not in graph["tools"]

    station.caps["supported_apis"].append("observe_area")
    readonly = PyRobotBridge(PyRobotSession(station.robot))
    try:
        readonly_tools = {s.name for s in readonly.tool_specs()}
        # stop() is idempotent and exposed whenever backend supported_apis authorizes it.
        assert "cap_sdk__stop" in readonly_tools
        for name in (
            "move_to_pose",
            "move_by_pose",
            "set_gripper",
            "start_global_scan",
            "observe_area",
            "set_skillhand",
        ):
            assert "cap_sdk__" + name not in readonly_tools
            assert not policy(readonly, f"result = pyrobot.{name}()")["ok"]
        assert not station.commands and not station.stopped.is_set()
        assert readonly.call("cap_sdk__stop", {}).structuredContent["ok"]
        assert station.stopped.is_set()
    finally:
        readonly.arrays.close()


def test_optional_expected_model_and_partial_apis(station):
    # Default allows any robot_model (e.g. G1 or S2).
    station.caps["robot_model"] = "unitree_g1"
    session = PyRobotSession(station.robot)
    assert session.caps.robot_model == "unitree_g1"
    with pytest.raises(ValueError, match="unexpected robot model"):
        PyRobotSession(station.robot, expected_model="ubt_cruzr_s2")

    # Motion requires backend stop authorization.
    station.caps["supported_apis"] = ["get_state", "set_gripper"]
    bridge = PyRobotBridge(PyRobotSession(station.robot, allow_motion=True))
    try:
        graph = bridge.call("get_capability_graph", {}).structuredContent
        assert set(graph["tools"]) == {
            "get_capability_graph",
            "cap_run_program",
            "cap_read_array",
            "cap_sdk__get_capabilities",
            "cap_sdk__get_state",
        }
        assert not graph["capabilities"]["motion_enabled"]
    finally:
        bridge.arrays.close()


def test_live_capabilities_and_dual_reads(station, native):
    station.caps["ee_links"]["left"] = "live"
    v = policy(
        native,
        """c = pyrobot.get_capabilities()
states = pyrobot.get_state(arm="dual")
forces = pyrobot.get_raw_wrench("dual")
result = [c, states, forces]""",
    )
    assert v["ok"], v
    c, states, forces = v["result"]
    assert c == {"success": True, "data": station.caps, "error": None}
    assert states["data"][0]["ee_pose"] == station.pose
    assert states["data"][1]["gripper_width"] is None
    assert [w["frame_id"] for w in forces["data"]] == ["ft", "right_ft"]
    assert station.paths.count(("GET", "/robot/capabilities")) == 2
    assert station.paths.count(("GET", "/robot/state?arm=dual")) == 1
    assert station.paths.count(("GET", "/robot/raw-wrench?arm=dual")) == 1
    station.caps["supported_apis"] = ["get_state"]
    assert native.call("cap_sdk__get_capabilities").structuredContent["ok"]
    assert not policy(native, 'result = pyrobot.capture("head")')["ok"]
    assert not native.call("get_capability_graph").structuredContent["capabilities"][
        "motion_enabled"
    ]


def test_session_loss_is_sticky_and_health_is_passive(station, native):
    with TestClient(create_app(native.session)) as client:
        initial = client.get("/health").json()
        assert initial["service_ok"] and initial["ok"]
        assert initial["session_status"]["state"] == "last_success"
        station.mode = "missing"
        failed = policy(native, "result = pyrobot.get_state('dual')")
        status = failed["session_status"]
        assert status["state"] == "invalid" and failed["motion_locked"]
        assert status["message"] == failed["result"]["error"]["message"] == "No matching session"
        assert failed["backend_error"] == failed["calls"][0]["error"]
        health = client.get("/health").json()
        assert health["service_ok"] and not health["ok"] and not health["motion_enabled"]
        assert health["session_status"] == status
        graph = native.call("get_capability_graph").structuredContent
        assert graph["session_status"] == status and "cap_sdk__set_gripper" not in graph["tools"]
        station.mode = "normal"
        blocked = native.call("cap_sdk__get_capabilities").structuredContent
        assert not blocked["ok"] and not blocked["calls"] and "session invalid" in blocked["error"]
        assert not policy(native, "result = pyrobot.set_gripper('open', 'left')")["ok"]
        assert [p for p in station.paths if p[1] != "/session/heartbeat"] == [
            ("POST", "/session"),
            ("GET", "/robot/capabilities"),
            ("GET", "/robot/state?arm=dual"),
        ]
        # Stop remains available and cannot resurrect the invalid session.
        stopped = policy(native, "result = pyrobot.stop()")
        assert stopped["ok"] and stopped["session_status"] == status
        assert station.stopped.is_set() and not station.commands


def test_expired_session_stops_old_policy_without_phantom_calls(station, native):
    station.mode = "expired"
    v = policy(
        native,
        """state = pyrobot.get_state('dual')
wrench = pyrobot.get_raw_wrench('dual')
result = pyrobot.capture('head')""",
    )
    assert not v["ok"] and v["backend_error"]["message"] == "Session expired"
    assert [c["tool"] for c in v["calls"]] == ["pyrobot.get_state"]
    assert not any("raw-wrench" in p or "capture" in p for _, p in station.paths)


@pytest.mark.parametrize(
    "mode,method,code,message",
    [
        ("expired", "get_state", "ROBOT_NOT_READY", "Session expired"),
        ("missing", "set_gripper", "ROBOT_NOT_READY", "No matching session"),
        ("missing", "stop", "MOTION_STATE_UNKNOWN", "No matching session"),
        ("expired", "stop", "MOTION_STATE_UNKNOWN", "Session expired during operation"),
        (
            "expire_on_poll",
            "set_gripper",
            "MOTION_STATE_UNKNOWN",
            "Session expired during operation",
        ),
    ],
)
def test_explicit_session_loss_all_paths(station, native, mode, method, code, message):
    station.mode = mode
    args = {"get_state": "'left'", "set_gripper": "'open', 'left'", "stop": ""}[method]
    v = policy(native, f"result = pyrobot.{method}({args})")
    assert not v["ok"] and v["session_status"]["state"] == "invalid"
    assert v["result"]["error"] == v["backend_error"] == v["calls"][0]["error"]
    assert v["backend_error"]["code"] == code
    assert v["backend_error"]["message"] == v["session_status"]["message"] == message
    assert v["motion_locked"] and "set_gripper" not in native.session.available()
    assert len(station.commands) == int(mode == "expire_on_poll")


@pytest.mark.parametrize("code", ["TIMEOUT", "ROBOT_NOT_READY", "CAPTURE_FAILED"])
def test_transient_error_does_not_invalidate_session(native, monkeypatch, code):
    error = sdk.RobotError(code, "temporarily unavailable")
    monkeypatch.setattr(native.session.robot, "capture", lambda *_: sdk.Result(False, error=error))
    v = policy(native, "result = pyrobot.capture('head')")
    assert v["session_status"]["state"] == "unknown" and not v["motion_locked"]
    assert v["session_status"]["error_code"] == code
    live = native.call("cap_sdk__get_capabilities").structuredContent
    assert live["ok"] and live["session_status"]["state"] == "last_success"


@pytest.mark.parametrize("failure", ["get_state", "move_by_pose"])
def test_failure_interrupts_only_this_policys_motion(station, native, monkeypatch, failure):
    error = sdk.RobotError("INVALID_ARGUMENT", "rejected")
    monkeypatch.setattr(native.session.robot, failure, lambda *_: sdk.Result(False, error=error))
    first = (
        "get_state('dual')"
        if failure == "get_state"
        else "move_by_pose(DeltaPose6D(dx=0.01), 1, 'left')"
    )
    reply = policy(
        native,
        f"""r = pyrobot.{first}
feedback = pyrobot.get_state('right')
stop = pyrobot.stop()
result = pyrobot.set_gripper('open', 'left')""",
    )
    assert not reply["ok"] and "interrupted before set_gripper" in reply["error"]
    assert reply["backend_error"]["code"] == "INVALID_ARGUMENT"
    assert [c["tool"] for c in reply["calls"]] == [
        f"pyrobot.{failure}",
        "pyrobot.get_state",
        "pyrobot.stop",
    ]
    assert station.stopped.is_set() and not station.commands and not reply["motion_locked"]
    assert policy(native, "result = pyrobot.set_gripper('open', 'left')")["ok"]


def test_capability_snapshot_is_independent_of_policy(station, native):
    value = policy(
        native,
        """caps = pyrobot.get_capabilities().data
apis = caps.supported_apis
apis += ['extra']
joints = caps.joint_names['left']
joints += ['j3']
result = caps""",
    )
    assert value["result"]["supported_apis"][-1] == "extra"
    cached = native.call("get_capability_graph").structuredContent["capabilities"]
    assert cached["supported_apis"] == station.caps["supported_apis"]
    assert cached["joint_names"] == station.caps["joint_names"]


def test_record_types_match_sdk_and_nullable_depth(station, native):
    graph = native.call("get_capability_graph").structuredContent["sdk_policy"]
    types = graph["record_types"]
    expected = {
        name: [f.name for f in fields(getattr(sdk, name))]
        for name in sdk.__all__
        if is_dataclass(getattr(sdk, name))
    }
    assert (
        {name: list(record) for name, record in types.items()} == graph["record_fields"] == expected
    )
    assert types["Observation"]["depth"] == "np.ndarray | None"
    assert types["Observation"]["camera_pose"] == "Pose6D | None"
    assert types["Wrench"]["timestamp"] == "float | None"
    assert types["Result"]["data"] == "T | None"
    assert types["RobotCapabilities"]["cameras"] == "list[CameraCapability]"
    example = (Path(__file__).parents[1] / "examples/pyrobot/sdk_rgbd.py").read_text()
    station.depth = None
    assert policy(native, example)["result"]["summary"] is None
    station.depth = np.full((2, 2), np.nan, dtype=np.float32)
    assert policy(native, example)["result"]["summary"]["valid_fraction"] == 0


def test_nan_mask_for_invalid_depth(native):
    assert "nan" in native.call("get_capability_graph").structuredContent["sdk_policy"]["numpy"]
    reply = policy(
        native,
        """d = np.array([0.25, 1.0, 2.5, 0, np.nan])
masked = np.where(np.isfinite(d) & (d > 0), d, np.nan)
result = [np.nanmedian(masked), np.nanmean(masked), masked[3]]""",
    )
    assert reply["ok"] and not reply["calls"]
    assert reply["result"] == [1.0, 1.25, {"nonfinite": "nan"}]


def test_policy_dtype_formatting_and_array_reference_errors(native):
    v = policy(
        native,
        """shot = pyrobot.capture('head')
result = [str(shot.data.rgb.dtype), str(shot.data.depth.dtype), str(42), np.array([1], dtype=str).dtype]""",
    )
    assert v["ok"] and v["result"] == ["uint8", "float32", "42", np.dtype("U1").str]
    assert not policy(native, "result = __import__('os')")["ok"]
    bad = policy(native, "result = load_array(np.ones(2))")
    assert "ref string" in bad["error"] and "expired" not in bad["error"]
    assert "expired" in policy(native, "result = load_array('stale')")["error"]


def test_allowed_numpy_dtypes_as_values_and_constructors(native):
    names = ("float32", "float64", "int32", "int64", "uint8", "uint16", "bool_")
    graph = native.call("get_capability_graph").structuredContent["sdk_policy"]
    assert set(names) <= set(graph["numpy"])
    for name in names:
        v = policy(native, f"result = [np.asarray([1], dtype=np.{name}).dtype, np.{name}(1)]")
        assert v["ok"] and not v["calls"]
        assert v["result"] == [np.dtype(getattr(np, name)).str, 1]
    for bad in ("np.object_", "np.dtype('O')", "np.float64.__name__"):
        assert not policy(native, f"result = {bad}")["ok"]


def test_reuse_observation_by_rgb_ref(station, native):
    station.pose.update(qx=0.8, qw=-0.6)
    first = native.call("cap_sdk__capture", {"camera": "head"}).structuredContent["result"]["data"]
    ref = first["rgb"]["ref"]
    assert set(first) == {f.name for f in fields(sdk.Observation)}
    # A later observation from the same camera must not replace the first.
    station.depth = station.pose = station.intrinsics = None
    later = policy(native, "result = [pyrobot.capture('head').data]")["result"][0]
    code = f"""a = load_observation('{ref}')
b = load_observation('{later["rgb"]["ref"]}')
result = [a.camera, a.timestamp, a.camera_pose, a.intrinsics, a.rgb[1,1,2],
          np.isnan(a.depth[1,1]), b.depth, b.intrinsics, b.camera_pose]"""
    reply = policy(native, code)
    assert reply["ok"] and not reply["calls"]
    assert reply["result"] == [
        "head",
        first["timestamp"],
        first["camera_pose"],
        first["intrinsics"],
        11,
        True,
        None,
        None,
        None,
    ]
    obs = native.arrays.load_observation(ref)
    assert isinstance(obs, sdk.Observation) and obs.camera_pose.qw == -0.6
    assert not obs.rgb.flags.writeable and not obs.depth.flags.writeable
    assert station.paths.count(("POST", "/robot/capture")) == 2


def test_observation_reference_scope_and_preflight(station, native):
    shot = policy(native, "result = pyrobot.capture('head')")["result"]["data"]
    rgb_only = policy(native, "result = pyrobot.capture('head').data.rgb")["result"]
    for ref in (rgb_only["ref"], shot["depth"]["ref"], "../file", None):
        bad = policy(native, f"result = load_observation({ref!r})")
        assert not bad["ok"] and "rgb.ref" in bad["error"]
    bad = policy(native, "g = pyrobot.set_gripper('open', 'left')\nresult = load_observation()")
    assert not bad["ok"] and not bad["calls"] and not station.commands
    native.arrays.close()
    assert not policy(native, f"result = load_observation('{shot['rgb']['ref']}')")["ok"]


def test_native_rgbd_multiframe_bytes_and_reuse(station, native):
    reply = native.call(
        "cap_run_program",
        dict(
            code="""a = pyrobot.capture("head")
b = pyrobot.capture(camera="head")
d = a.data.depth
z = d[np.isfinite(d) & (d > 0)]
total = 0.0
for i in range(len(z)):
    total += z[i]
result = [a, b, total / len(z), d[1, 1], b.data.rgb[1, 1, 2], b.data.intrinsics.fx]""",
        ),
    )
    v = reply.structuredContent
    assert v["ok"], v
    a, b, *values = v["result"]
    assert values == [1.5, {"nonfinite": "nan"}, 11, 10.0]
    assert len([i for i in reply.content if i.type == "image"]) == 2
    for item in (a, b):
        assert item["data"]["camera_pose"] == station.pose
        for key in ["rgb", "depth"]:
            assert_array(native, item["data"][key], getattr(station, key))
    ref = a["data"]["depth"]["ref"]
    reuse = policy(native, f"z = load_array('{ref}')\nresult = [z[0,1], np.isnan(z[1,1]), z.shape]")
    assert reuse["result"] == [2.0, True, [2, 2]]
    assert station.paths.count(("POST", "/robot/capture")) == 2
    assert native.call("cap_read_array", dict(ref="../../file")).isError
    other = PyRobotBridge(PyRobotSession(station.robot))
    try:
        assert other.call("cap_read_array", dict(ref=ref)).isError
    finally:
        other.arrays.close()
    native.arrays.close()
    assert native.call("cap_read_array", dict(ref=ref)).isError


def test_sdk_dual_motions_exact_wire(station, native):
    v = policy(
        native,
        """p = Pose6D(0.8, 0, 0.1, 0, 0, 0.6, 0.8)
q = Pose6D(0.3, 0.4, 0.5, 0, 0, 0, 1)
a = pyrobot.move_to_pose([p, q], 35.5, "dual")
if a.success:
    b = pyrobot.move_by_pose([DeltaPose6D(dy=0.2), DeltaPose6D(drz=-0.3)], 0.75, "dual")
if b.success:
    c = pyrobot.set_gripper(["open", 0.024], "dual")
result = [a, b, c]""",
    )
    assert v["ok"], v
    assert v["result"] == [dict(success=True, data=None, error=None)] * 3
    assert station.commands == [
        dict(
            arm="dual",
            target_pose=[
                dict(x=0.8, y=0, z=0.1, qx=0, qy=0, qz=0.6, qw=0.8),
                dict(x=0.3, y=0.4, z=0.5, qx=0, qy=0, qz=0, qw=1),
            ],
            duration_s=35.5,
        ),
        dict(
            arm="dual",
            delta_pose=[
                dict(dx=0, dy=0.2, dz=0, drx=0, dry=0, drz=0),
                dict(dx=0, dy=0, dz=0, drx=0, dry=0, drz=-0.3),
            ],
            duration_s=0.75,
        ),
        dict(arm="dual", action=["open", 0.024], duration_s=1.0),
    ]
    assert not any(path.startswith("/robot/state") for _, path in station.paths)


def test_native_scan_cloud_bbox_and_math_helpers(station, native):
    v = policy(
        native,
        """h = (float(np.deg2rad(-30)), float(np.deg2rad(30)))
step = float(np.pi / 12)
s = pyrobot.start_global_scan(horizontal_range=h, vertical_step=step)
if s.success:
    bbox = BBox3D(Vec3(0, 0, 0), (1, 1, 1))
    c = pyrobot.get_scene_point_cloud(bbox)
    dist = float(np.linalg.norm(c.data.xyz[1] - c.data.xyz[0]))
    sq = dist ** 2
result = [s, c, np.mean(c.data.xyz[:, 2]), dist, sq]""",
    )
    assert v["ok"], v
    assert station.commands[0]["horizontal_range"] == pytest.approx(
        [np.deg2rad(-30), np.deg2rad(30)]
    )
    assert station.commands[0]["vertical_step"] == pytest.approx(np.pi / 12)
    assert station.boxes == [{"min_xyz": {"x": 0, "y": 0, "z": 0}, "max_xyz": [1, 1, 1]}]
    assert_array(native, v["result"][1]["data"]["xyz"], station.xyz)
    assert_array(native, v["result"][1]["data"]["rgb"], station.colors)
    assert v["result"][2] == pytest.approx(0.45)
    assert v["result"][3] == pytest.approx(np.linalg.norm([0.3, 0.3, 0.3]), rel=1e-5)
    assert v["result"][4] == pytest.approx(0.27, rel=1e-5)

    assert native.call("cap_sdk__start_global_scan", {}).structuredContent["ok"]
    assert station.commands[-1] == {}
    station.xyz = np.empty((0, 3), np.float32)
    station.colors = None
    reply = native.call("cap_sdk__get_scene_point_cloud", {}).structuredContent
    assert station.boxes[-1] is None
    assert reply["result"]["data"]["rgb"] is None
    assert_array(native, reply["result"]["data"]["xyz"], station.xyz)


def test_simulated_bbox_input_and_recovery(station, native):
    station.mode = "scan"
    v = policy(native, "result = pyrobot.get_scene_point_cloud()")
    assert v["backend_error"]["code"] == "SCENE_NOT_AVAILABLE"
    assert policy(native, "result = pyrobot.start_global_scan()")["ok"]
    v = policy(native, "result = pyrobot.get_scene_point_cloud(((0,0,0),(1,1,1)))")
    assert v["backend_error"]["code"] == "INVALID_ARGUMENT"
    v = policy(native, "result = pyrobot.get_scene_point_cloud(BBox3D((0,0,0),(0.2,1,1)))")
    assert v["ok"] and v["result"]["data"]["xyz"]["shape"] == [1, 3]
    assert station.commands == [{}]


def test_native_sdk_error_branch_no_auto_rescan(station, native):
    station.mode = "no_scene"
    v = policy(
        native,
        """r = pyrobot.get_scene_point_cloud()
if not r.success:
    info = [r.error.code, r.error.message, r.error.details["id"]]
result = [info, r]""",
    )
    assert not v["ok"] and v["result"][0] == ["SCENE_NOT_AVAILABLE", "missing", 42]
    assert v["result"][1]["error"] == v["backend_error"] == v["calls"][0]["error"]
    assert not station.commands


@pytest.mark.parametrize(
    "bad",
    [
        "import os",
        "a=pyrobot.close()",
        "a = pyrobot.get_state()",
        "a = np.load('file')",
        "a = np.linalg.solve([[1]], [1])",
        "a = pyrobot.__class__",
        "a = open('file')",
        "pyrobot = 1",
        "a = pyrobot.get_state('left').data.__dict__",
        "a = pyrobot.get_state('right').data.timestamp.real",
    ],
)
def test_sdk_preflight(station, native, bad):
    v = policy(native, 'a = pyrobot.set_gripper("open","left")\n' + bad + "\nresult = a")
    assert not v["ok"] and not station.commands


@pytest.mark.parametrize("name", ["true", "false", "null", "misspelled"])
def test_unknown_result_name_precedes_motion(station, native, name):
    code = f'g = pyrobot.set_gripper("open", "left")\nresult = {{"ok": {name}}}'
    v = policy(native, code)
    assert not v["ok"] and not v["calls"] and not station.commands
    assert f"line 2: undefined name '{name}'" in v["error"]


def test_pixel_indices_and_python_names(native):
    v = policy(
        native,
        """
y, x = np.indices((3, 4))
valid = (x >= 2) & (y == 1)
true = int(np.count_nonzero(valid))
result = [true, True, False, None, "null", float(np.min(np.where(valid, x, np.inf)))]
""",
    )
    assert v["ok"] and v["result"] == [2, True, False, None, "null", 2.0]


def test_sdk_result_required_on_all_final_paths(station, native):
    branch = """if True:
    result = 1
elif False:
    result = 2
else:
    if True:
        result = 3
"""
    for missing in (branch, branch + "    else:\n        other = 4"):
        v = policy(native, "g = pyrobot.set_gripper('open', 'left')\n" + missing)
        assert "every final" in v["error"] and not v["calls"] and not station.commands
    complete = branch + "    else:\n        result = 4"
    assert policy(native, complete)["result"] == 1
    assert policy(native, complete.replace("True", "False"))["result"] == 4
    assert policy(native, "result = 3\nif False:\n    result = 1")["result"] == 3
    assert policy(native, complete + "\nvalue = 42")["result"] == 1
    assert not policy(native, "for i in range(0):\n    result = 3")["ok"]


def test_runtime_error_points_to_policy_after_successful_call(native):
    v = policy(native, "pyrobot.get_state('left')\nitems=[]\nresult = items[0]")
    assert not v["ok"] and len(v["calls"]) == 1 and v["calls"][0]["ok"]
    assert v["error"] == "line 3: IndexError: list index out of range"
    # An error inside an approved function must still point at the caller.
    v = policy(native, "a=np.zeros(2)\nresult=np.reshape(a, (3,))")
    assert v["error"].startswith("line 2: ValueError:") and "Traceback" not in v["error"]


def test_numpy_elementwise_bounds(native):
    graph = native.call("get_capability_graph").structuredContent["sdk_policy"]
    assert {"maximum", "minimum"}.issubset(graph["numpy"])
    assert policy(native, "a=np.array([1,3])\nresult=list(np.minimum(np.maximum(a,2),3))")[
        "result"
    ] == [2, 3]
    for code in ("np.maximum(a)", "np.minimum(a, 2, a)", "np.maximum(1, a, out=a)"):
        v = policy(native, "pyrobot.get_state('left')\na=np.array([1])\nresult=" + code)
        assert not v["ok"] and not v["calls"] and "output buffer" in v["error"]


def test_numeric_array_methods(native):
    v = policy(
        native,
        """a = np.array([[1,2], [3,4]], dtype=np.int32)
b = a[:, :].astype(np.float32).T
result = [str(a.dtype), str(b.dtype), b[0,1], np.transpose(b)[1,0],
          bool(b[1,0].astype(dtype=np.bool_, copy=False))]""",
    )
    assert v["ok"] and v["result"] == ["int32", "float32", 3, 3, True]
    for expr in (
        "a.astype",
        "a.astype()",
        "a.astype('O')",
        "a.tofile('x')",
        "a.T.copy()",
        "a.astype(np.float32, out=a)",
        "_astype(a, np.int32)",
        "a.__class__.astype(a, int)",
    ):
        assert not policy(native, "a = np.array([1])\nresult = " + expr)["ok"], expr


def test_agent_policy_diagnostics(station, native):
    graph = native.call("get_capability_graph", {}).structuredContent["sdk_policy"]
    assert "load_observation" in graph["builtins"]
    assert ".append()" in graph["syntax"]
    assert "Runtime errors" in graph["syntax"]
    assert "pyrobot_sdk.types." not in json.dumps(graph)
    assert "bbox: BBox3D" in graph["methods"]["get_scene_point_cloud"]
    assert "indices" in graph["numpy"]
    assert "get_capability_graph.capabilities" in graph["methods"]["get_capabilities"]
    assert "pi" in graph["numpy"] and "linalg.norm" in graph["numpy"]
    rejected = policy(native, "result = list(i for i in range(2))")
    assert "GeneratorExp" in rejected["error"] and "range loop" in rejected["error"]
    assert policy(native, "result = list(np.asarray([1, 2])[:])")["result"] == [1, 2]
    for bad, hint in [
        ("d['x'] = 2", "index assignment"),
        ("d['x'] += 2", "variables"),
        ("d['x'].append(2)", "append"),
        ("x = d.ref", "without .ref"),
    ]:
        v = policy(
            native, f"d = {{'x': []}}\ng = pyrobot.set_gripper('open', 'left')\n{bad}\nresult = d"
        )
        assert "line 3" in v["error"] and hint in v["error"]
        assert not v["calls"] and not station.commands


def test_concurrent_reads_and_robot_busy_during_motion(station, native):
    """Match native SDK concurrency: reads and stop run concurrently, motions return ROBOT_BUSY."""
    station.mode = "wait"
    with ThreadPoolExecutor(max_workers=4) as pool:
        scan = pool.submit(
            policy,
            native,
            's = pyrobot.start_global_scan()\nresult = pyrobot.set_gripper("open", "left")',
        )
        assert station.started.wait(5)
        state = native.call("cap_sdk__get_state", {"arm": "dual"}).structuredContent
        shot = native.call("cap_sdk__capture", {"camera": "head"}).structuredContent
        wrench = native.call("cap_sdk__get_raw_wrench", {"arm": "left"}).structuredContent
        busy = native.call(
            "cap_sdk__set_gripper", {"action": "open", "arm": "left"}
        ).structuredContent
        assert state["ok"] and len(state["result"]["data"]) == 2
        assert shot["ok"] and shot["result"]["data"]["camera"] == "head"
        assert wrench["ok"] and wrench["result"]["data"]["frame_id"] == "ft"
        assert not busy["ok"] and busy["backend_error"]["code"] == "ROBOT_BUSY"
        assert not native.call("cap_sdk__stop", {}).isError
        v = scan.result(timeout=5)
        assert v["backend_error"]["code"] == "CANCELLED" and not v["motion_locked"]
        assert "interrupted" in v["error"]
    assert station.commands == [{}]


def test_native_stop_failure_and_unknown_motion_lock(station, native):
    station.mode = "stop_error"
    v = policy(native, "result = pyrobot.stop()")
    assert not v["ok"] and v["motion_locked"] and v["backend_error"]["details"] == {"id": 9}
    assert v["session_status"]["state"] == "unknown"
    assert not policy(native, 'result=pyrobot.set_gripper("open","right")')["ok"]
    assert not station.commands

    station.mode = "unknown"
    b = PyRobotBridge(PyRobotSession(station.robot, allow_motion=True))
    try:
        v = policy(b, 'result = pyrobot.set_gripper("close","left")')
        assert v["backend_error"]["details"] == {"id": "abc"} and v["motion_locked"]
        assert v["session_status"]["state"] == "unknown"
        assert not b.call(
            "cap_sdk__set_gripper", dict(action="open", arm="left")
        ).structuredContent["ok"]
        assert len(station.commands) == 1
    finally:
        b.arrays.close()


def test_shutdown_stops_active_motion_only(station):
    # Idle shutdown must not issue a spurious stop().
    with TestClient(create_app(PyRobotSession(station.robot, allow_motion=True))):
        pass
    assert not station.stopped.is_set()

    # Active in-flight motion gets stopped on shutdown.
    station.mode = "wait"
    session = PyRobotSession(station.robot, allow_motion=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(session.invoke, "start_global_scan")
        assert station.started.wait(5)
        session.shutdown()
        result = future.result(timeout=5)
        assert not result.success and result.error.code == "CANCELLED"
        assert station.stopped.is_set()


def test_codex_image_mode_keeps_full_json_and_jpeg_per_request(station, monkeypatch):
    with TestClient(create_app(PyRobotSession(station.robot))) as client:

        def program(code, *, codex):
            headers = {"accept": "application/json, text/event-stream"}
            if codex:
                headers["X-ASPIRE-Image-Mode"] = "content"
            response = client.post(
                "/mcp/",
                headers=headers,
                json=dict(
                    jsonrpc="2.0",
                    id=1,
                    method="tools/call",
                    params=dict(name="cap_run_program", arguments={"code": code}),
                ),
            )
            return response.json()["result"]

        code = 'result = pyrobot.capture("head")'
        image = program(code, codex=True)
        assert "structuredContent" not in image
        payload, label, jpeg = image["content"]
        assert label["text"].startswith("camera: head")
        assert (
            jpeg["mimeType"] == "image/jpeg" and base64.b64decode(jpeg["data"])[:2] == b"\xff\xd8"
        )
        value = json.loads(payload["text"])
        assert value["ok"] and value["calls"] == [{"tool": "pyrobot.capture", "ok": True}]
        ref = value["result"]["data"]["depth"]["ref"]
        # A transcription error must fail without expiring the original frame.
        typo = program(f'result = load_array("{ref[:10]}{ref[11:]}")[0, 0]', codex=True)
        assert "unknown or expired array reference" in typo["structuredContent"]["error"]
        reuse = program(f'result = load_array("{ref}")[0, 0]', codex=True)
        assert reuse["structuredContent"]["result"] == station.depth[0, 0]
        assert reuse["structuredContent"]["calls"] == []
        assert station.paths.count(("POST", "/robot/capture")) == 1
        ordinary = program(code, codex=False)
        assert ordinary["structuredContent"] == json.loads(ordinary["content"][0]["text"])
        assert ordinary["content"][-1] == jpeg

        # With no usable preview, even content-only clients get structured results.
        station.mode = "no_scene"
        monkeypatch.setattr("cap_harness.agent.mcp._encode_jpeg", Mock(side_effect=OSError("JPEG")))
        failed = program(
            "shot = pyrobot.capture('head')\nresult = pyrobot.get_scene_point_cloud()", codex=True
        )
        value = failed["structuredContent"]
        assert len(failed["content"]) == 1 and value == json.loads(failed["content"][0]["text"])
        assert failed["isError"] and value["preview_error"]
        assert value["backend_error"] == value["result"]["error"] == value["calls"][1]["error"]
        assert value["backend_error"]["code"] == "SCENE_NOT_AVAILABLE"


def test_sdk_http_transport_all_direct_tools_and_examples(station):
    with TestClient(create_app(PyRobotSession(station.robot, allow_motion=True))) as client:

        def rpc(method, params):
            response = client.post(
                "/mcp/",
                headers={
                    "accept": "application/json, text/event-stream",
                    "MCP-Protocol-Version": "2025-11-25",
                },
                json=dict(jsonrpc="2.0", id=1, method=method, params=params),
            )
            assert response.status_code == 200, response.text
            return response.json()["result"]

        def call(name, **params):
            reply = rpc("tools/call", dict(name=name, arguments=params))
            assert not reply.get("isError"), reply
            return reply["structuredContent"]["result"]

        tool_names = {t["name"] for t in rpc("tools/list", {})["tools"]}
        assert "cap_run_program" in tool_names and "cap_sdk__move_to_pose" in tool_names
        assert client.get("/health").json()["motion_enabled"]
        assert call("cap_sdk__get_capabilities")["data"] == station.caps
        assert len(call("cap_sdk__get_state", arm="dual")["data"]) == 2
        assert len(call("cap_sdk__get_raw_wrench", arm="dual")["data"]) == 2
        examples = Path(__file__).parents[1] / "examples/pyrobot"
        assert (
            call("cap_run_program", code=(examples / "sdk_dual.py").read_text())[
                "height_difference_m"
            ]
            == 0.0
        )
        view = call("cap_run_program", code=(examples / "sdk_rgbd.py").read_text())
        assert view["summary"] == dict(valid_fraction=0.5, median_m=1.5)
        ref = view["capture"]["data"]["depth"]["ref"]
        chunk = call("cap_read_array", ref=ref)
        assert base64.b64decode(chunk["base64"]) == station.depth.tobytes()
        station.depth = None
        initial_pose = dict(station.pose)
        assert call("cap_sdk__capture", camera="head")["data"]["depth"] is None
        assert call(
            "cap_sdk__move_to_pose",
            target_pose=[initial_pose, initial_pose],
            duration_s=0.3,
            arm="dual",
        )["success"]
        assert call(
            "cap_sdk__move_by_pose",
            delta_pose=[{"dx": 0.1}, {"drz": 0.3}],
            duration_s=31.0,
            arm="dual",
        )["success"]
        assert call("cap_sdk__set_gripper", action=["close", 0.035], arm="dual")["success"]
        assert call(
            "cap_sdk__start_global_scan",
            horizontal_range=[-0.1, 0.1],
            vertical_range=[-0.2, 0.3],
            horizontal_step=0.2,
            vertical_step=0.1,
        )["success"]
        bbox = {"min_xyz": [0, 0, 0], "max_xyz": {"x": 1, "y": 1, "z": 2}}
        assert call("cap_sdk__get_scene_point_cloud", bbox=bbox)["success"]
        assert station.boxes == [bbox]
        assert station.commands[0]["target_pose"] == [initial_pose, initial_pose]
        assert station.commands[1]["delta_pose"][0]["dx"] == 0.1
        assert station.commands[2] == dict(action=["close", 0.035], arm="dual", duration_s=1.0)
        assert station.commands[3] == dict(
            horizontal_range=[-0.1, 0.1],
            vertical_range=[-0.2, 0.3],
            horizontal_step=0.2,
            vertical_step=0.1,
        )
        assert call("cap_sdk__stop") == dict(success=True, data=None, error=None)
        assert client.get("/health").json()["motion_enabled"]


def test_mock_single_right_arm_isolation(station, native):
    station.right_pose = dict(station.pose, y=-0.1)
    station.right_width = 0.04
    v = policy(
        native,
        """a = pyrobot.set_gripper(0.023, "right")
b = pyrobot.move_by_pose(DeltaPose6D(dz=0.02), 1.0, "right")
result = pyrobot.get_state("dual")""",
    )
    assert v["ok"], v
    left, right = v["result"]["data"]
    assert left["gripper_width"] == pytest.approx(0.05)
    assert right["gripper_width"] == pytest.approx(0.023)
    assert left["ee_pose"]["z"] == pytest.approx(0.4)
    assert right["ee_pose"]["z"] == pytest.approx(0.42)


def test_stop_and_unknown_motion_races(station, native, monkeypatch):
    # 1. Stop between Invocation.call entry and session.invoke must block follow-up motion.
    ready, resume = threading.Event(), threading.Event()
    real_invoke = native.session.invoke

    def paused_invoke(name, *args, **kwargs):
        if name == "set_gripper":
            ready.set()
            assert resume.wait(5)
        return real_invoke(name, *args, **kwargs)

    monkeypatch.setattr(native.session, "invoke", paused_invoke)
    with ThreadPoolExecutor(max_workers=2) as pool:
        task = pool.submit(
            policy,
            native,
            's = pyrobot.get_state("left")\nresult = pyrobot.set_gripper(0.025, "left")',
        )
        assert ready.wait(5)
        try:
            assert native.call("cap_sdk__stop", {}).structuredContent["ok"]
        finally:
            resume.set()
        reply = task.result(timeout=5)
        assert not reply["ok"] and "interrupted" in reply["error"]
        assert not any(p == "/robot/gripper" for _, p in station.paths)

    monkeypatch.setattr(native.session, "invoke", real_invoke)

    # 2. Policy pyrobot.stop() interrupts another in-flight policy's subsequent motions.
    station.mode = "wait"
    with ThreadPoolExecutor(max_workers=2) as pool:
        scan = pool.submit(
            policy,
            native,
            's = pyrobot.start_global_scan()\nresult = pyrobot.set_gripper(0.023, "left")',
        )
        assert station.started.wait(5)
        stopped = policy(native, "result = pyrobot.stop()")
        assert stopped["ok"]
        scan_reply = scan.result(timeout=5)
        assert scan_reply["calls"][0]["error"]["code"] == "CANCELLED"
        assert "interrupted" in scan_reply["error"]
        assert station.commands == [{}]

    # 3. MOTION_STATE_UNKNOWN return blocks concurrent motion before halted is observed.
    station.commands.clear()
    station.mode = "unknown"
    b = PyRobotBridge(PyRobotSession(station.robot, allow_motion=True))
    ready2, resume2 = threading.Event(), threading.Event()
    real_scan = station.robot.start_global_scan

    def paused_scan(*args, **kwargs):
        res = real_scan(*args, **kwargs)
        assert res.error.code == "MOTION_STATE_UNKNOWN"
        ready2.set()
        assert resume2.wait(5)
        return res

    monkeypatch.setattr(station.robot, "start_global_scan", paused_scan)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first_f = pool.submit(policy, b, "result = pyrobot.start_global_scan()")
            assert ready2.wait(5)
            try:
                station.mode = "normal"
                second = policy(b, 'result = pyrobot.set_gripper(0.023, "left")')
            finally:
                resume2.set()
            first = first_f.result(timeout=5)
        assert first["motion_locked"]
        assert not second["ok"]
        assert len(station.commands) == 1
    finally:
        b.arrays.close()


def test_dynamic_permissions_and_linalg_preflight(station, native):
    # Invalid np.linalg call fails preflight before any prior motion executes.
    bad = policy(native, 'a = pyrobot.set_gripper(0.023, "left")\nresult = np.linalg.norm()')
    assert not bad["ok"] and not bad["calls"] and not station.commands

    # Refreshing capabilities allows calling a newly authorized read method in the same policy.
    station.caps["supported_apis"].remove("capture")
    assert policy(native, "result = pyrobot.get_capabilities()")["ok"]
    station.caps["supported_apis"].append("capture")
    refreshed = policy(
        native,
        """c = pyrobot.get_capabilities()
if c.success and "capture" in c.data.supported_apis:
    result = pyrobot.capture("head")
else:
    result = c""",
    )
    assert refreshed["ok"] and refreshed["result"]["data"]["camera"] == "head"

    # Read-only session still blocks motions at preflight even with get_capabilities().
    readonly = PyRobotBridge(PyRobotSession(station.robot))
    try:
        denied = policy(
            readonly,
            'c = pyrobot.get_capabilities()\nresult = pyrobot.set_gripper(0.02, "left")',
        )
        assert not denied["ok"] and not denied["calls"] and not station.commands
    finally:
        readonly.arrays.close()


@pytest.mark.parametrize(
    "sig,diagnose,inherit",
    [
        (signal.SIGINT, False, False),
        (signal.SIGTERM, False, False),
        (signal.SIGTERM, True, False),
        (signal.SIGINT, False, True),
    ],
)
def test_signal_stops_active_motion_releases_session_and_logs_failure(
    tmp_path, sig, diagnose, inherit
):
    started = threading.Event()
    heartbeat = threading.Event()
    stop_seen = threading.Event()
    release = threading.Event()
    paths: list[tuple[str, str]] = []
    fail_stop = sig == signal.SIGTERM

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def handle_req(self):
            key = self.path.split("/api/v1")[-1]
            paths.append((self.command, key))
            payload = None
            error = None
            if key == "/session" and self.command == "POST":
                payload = {"session_id": "fake"}
            elif key == "/robot/capabilities":
                payload = dict(
                    robot_model="mock",
                    arms=["left"],
                    joint_names={},
                    ee_links={},
                    end_effectors={},
                    cameras=[],
                    gripper_limits={},
                    supported_apis=["get_capabilities", "stop", "start_global_scan", "set_gripper"],
                )
            elif self.command == "POST" and key in ("/scene/global-scan", "/robot/gripper"):
                payload = {"operation_id": self.headers["X-Operation-Id"]}
            elif key == "/operations/current":
                stop_seen.set()
                if fail_stop:
                    error = dict(code="MOTION_STATE_UNKNOWN", message="lost", details={"id": 9})
            elif key.startswith("/operations/"):
                started.set()
                payload = dict(
                    status="succeeded" if release.is_set() or stop_seen.is_set() else "running"
                )
            elif key == "/session/heartbeat":
                heartbeat.set()
            elif key != "/session":
                raise AssertionError(key)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(dict(success=error is None, data=payload, error=error)).encode()
            )

        do_GET = do_POST = do_DELETE = handle_req

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    log_dir = tmp_path / "sig-logs"
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        backend = f"http://127.0.0.1:{httpd.server_port}"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            address = ["--listen-fd", str(sock.fileno())] if inherit else ["--port", str(port)]
            if not inherit:
                sock.close()
            url = f"http://127.0.0.1:{port}"
            trace_path = tmp_path / "trace.jsonl"
            entry = ["-m", "cap_harness.pyrobot.server"]
            if diagnose:
                script = Path(__file__).parents[1] / "scripts/diagnose_pyrobot.py"
                entry = [str(script), "--trace-file", str(trace_path)]
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    *entry,
                    "--backend-url",
                    backend,
                    *address,
                    "--allow-motion",
                    "--log-dir",
                    str(log_dir),
                ],
                pass_fds=(sock.fileno(),) if inherit else (),
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
        try:
            deadline = time.monotonic() + 20
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    health = json.loads(opener.open(url + "/health", timeout=2).read())
                    run_dir = Path(health["log_dir"])
                    break
                except OSError:
                    time.sleep(0.05)
            else:
                raise AssertionError("server failed to start")
            if diagnose:
                assert heartbeat.wait(5)
            req = urllib.request.Request(
                url + "/mcp/",
                data=json.dumps(
                    dict(
                        jsonrpc="2.0",
                        id=1,
                        method="tools/call",
                        params=dict(
                            name="cap_run_program",
                            arguments=dict(
                                code='s = pyrobot.start_global_scan()\nif s.success:\n    result = pyrobot.set_gripper(0.023, "left")\nelse:\n    result = s'
                            ),
                        ),
                    )
                ).encode(),
                headers={
                    "Content-Type": "application/json",
                    "accept": "application/json, text/event-stream",
                    "MCP-Protocol-Version": "2025-11-25",
                },
            )
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(lambda: json.loads(opener.open(req, timeout=12).read()))
                assert started.wait(6)
                proc.send_signal(sig)
                assert stop_seen.wait(1.0)
                release.set()
                future.result(timeout=8)
            _, stderr = proc.communicate(timeout=10)
            assert stop_seen.is_set()
            assert ("DELETE", "/operations/current") in paths
            assert ("DELETE", "/session") in paths
            assert ("POST", "/robot/gripper") not in paths
            if diagnose:
                raw = trace_path.read_text()
                assert "fake" not in raw and "X-Robot-Session" not in raw
                rows = [json.loads(line) for line in raw.splitlines()]
                assert any(r["path"] == "/session/heartbeat" and r["ok"] for r in rows)
                assert any(r["path"] == "/operations/{id}" for r in rows)
                assert any(r["error"] == "MOTION_STATE_UNKNOWN" for r in rows)
                assert all(r["seconds"] >= 0 for r in rows)
                assert rows[-1]["method"] == "DELETE" and rows[-1]["path"] == "/session"
            else:
                assert not trace_path.exists()
            events = [
                json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()
            ]
            shutdown_events = [e for e in events if e["tool"] == "_shutdown_stop"]
            assert len(shutdown_events) == 1
            if fail_stop:
                assert not shutdown_events[0]["ok"]
                assert shutdown_events[0]["backend_error"]["code"] == "MOTION_STATE_UNKNOWN"
                assert "pyrobot shutdown stop failed" in stderr
            else:
                assert shutdown_events[0]["ok"]
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            httpd.shutdown()


def test_run_recorder_persists_artifacts(station, tmp_path):
    log_dir = tmp_path / "run1"
    with TestClient(create_app(PyRobotSession(station.robot), log_dir=log_dir)) as client:
        health = client.get("/health").json()
        assert health["sdk_version"] == "0.1.0" and not health["g1_mujoco"]
        run_dir = Path(health["log_dir"])
        assert run_dir.parent == log_dir

        def rpc(name, **params):
            response = client.post(
                "/mcp/",
                headers={
                    "accept": "application/json, text/event-stream",
                    "MCP-Protocol-Version": "2025-11-25",
                },
                json=dict(
                    jsonrpc="2.0",
                    id=1,
                    method="tools/call",
                    params=dict(name=name, arguments=params),
                ),
            )
            return response.json()["result"]

        code = 'shot = pyrobot.capture("head")\nresult = shot\n\n'
        res = rpc("cap_run_program", code=code)
        ref = res["structuredContent"]["result"]["data"]["depth"]["ref"]
        rpc("cap_read_array", ref=ref, offset=0, length=16)

    metadata = json.loads((run_dir / "session.json").read_text())
    assert metadata["capabilities"]["sdk_version"] == health["sdk_version"]
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    assert [e["tool"] for e in events] == ["cap_run_program", "cap_read_array"]
    assert events[0]["session_status"]["state"] == "last_success"
    assert (run_dir / events[0]["policy_file"]).read_bytes() == code.encode()
    assert len(events[0]["image_files"]) == 1
    assert (run_dir / events[0]["image_files"][0]).is_file()
    assert "omitted" in events[1]["result"]["base64"]
    saved_npy = run_dir / "arrays" / f"{ref}.npy"
    assert saved_npy.is_file()
    np.testing.assert_array_equal(np.load(saved_npy), station.depth)

    # New session allocates a separate run directory, preserves old policies, and rejects expired refs.
    fresh = PyRobotBridge(PyRobotSession(station.robot), log_dir=log_dir)
    try:
        assert fresh.recorder is not None
        assert fresh.recorder.root.parent == log_dir
        assert fresh.recorder.root != run_dir
        assert policy(fresh, "result = 2")["ok"]
        assert (run_dir / "policies" / "0001.py").read_bytes() == code.encode()
        assert (fresh.recorder.root / "policies" / "0001.py").read_bytes() == b"result = 2"
        assert fresh.call("cap_read_array", dict(ref=ref)).isError
        rgb_ref = res["structuredContent"]["result"]["data"]["rgb"]["ref"]
        assert not policy(fresh, f"result = load_observation('{rgb_ref}')")["ok"]
    finally:
        fresh.arrays.close()


def test_mock_default_dual_arm_writes(station, native):
    v = policy(
        native,
        'a = pyrobot.set_gripper([0.023, 0.031], "dual")\nresult = pyrobot.get_state("dual")',
    )
    assert v["ok"], v
    assert [s["gripper_width"] for s in v["result"]["data"]] == pytest.approx([0.023, 0.031])


def test_stop_failure_locks_before_releasing_stopping(station, native, monkeypatch):
    station.mode = "stop_error"
    entered, resume = threading.Event(), threading.Event()
    real_stop = station.robot.stop

    def paused_stop():
        res = real_stop()
        entered.set()
        assert resume.wait(5)
        return res

    monkeypatch.setattr(station.robot, "stop", paused_stop)
    with ThreadPoolExecutor(max_workers=2) as pool:
        stop_future = pool.submit(lambda: native.call("cap_sdk__stop", {}).structuredContent)
        assert entered.wait(5)
        try:
            grip = policy(native, 'result = pyrobot.set_gripper(0.023, "left")')
        finally:
            resume.set()
        stop_reply = stop_future.result(timeout=5)
    assert not stop_reply["ok"] and stop_reply["motion_locked"]
    assert not grip["ok"]
    assert not station.commands

    # Verify exception path also locks atomically inside _state_lock before clearing _stopping.
    b = PyRobotBridge(PyRobotSession(station.robot, allow_motion=True))
    try:

        def boom():
            raise RuntimeError("transport crashed")

        monkeypatch.setattr(station.robot, "stop", boom)
        with pytest.raises(RuntimeError, match="transport crashed"):
            b.session.invoke("stop")
        assert b.session.halted.is_set()
        assert not b.session._stopping
    finally:
        b.arrays.close()


def test_cancelled_policy_self_stop_cannot_resurrect(station, native):
    station.mode = "wait"
    code = """s = pyrobot.start_global_scan()
if not s.success:
    cleanup = pyrobot.stop()
result = pyrobot.set_gripper(0.023, "left")"""
    with ThreadPoolExecutor(max_workers=2) as pool:
        f = pool.submit(policy, native, code)
        assert station.started.wait(5)
        stop = native.call("cap_sdk__stop", {}).structuredContent
        assert stop["ok"]
        reply = f.result(timeout=5)
    assert not reply["ok"] and "interrupted" in reply["error"]
    assert station.paths.count(("DELETE", "/operations/current")) == 2
    assert not any(p == "/robot/gripper" for _, p in station.paths)


def test_read_intervention_required_locks_motion(station, native, monkeypatch):
    monkeypatch.setattr(
        station.robot,
        "get_state",
        lambda *a, **kw: sdk.Result(
            False, error=sdk.RobotError("INTERVENTION_REQUIRED", "e-stop active")
        ),
    )
    status = policy(native, "result = pyrobot.get_state('left')")
    grip = policy(native, 'result = pyrobot.set_gripper(0.023, "left")')
    assert status["motion_locked"]
    assert not grip["ok"]
    assert not station.commands


@pytest.mark.parametrize("width,height", [(1280, 800), (641, 1025), (32, 24)])
def test_preview_uses_original_pixel_grid(station, native, width, height):
    from io import BytesIO

    from PIL import Image

    station.intrinsics.update(width=width, height=height)
    station.rgb = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
    station.depth = np.arange(height * width, dtype=np.float32).reshape(height, width)
    reply = native.call("cap_sdk__capture", {"camera": "head"})
    _, label, jpeg = reply.content
    assert f"camera: head (call 1, t=1) | original {width}x{height}" in label.text
    with Image.open(BytesIO(base64.b64decode(jpeg.data))) as image:
        image.load()
        assert image.size == (width, height)
    obs = native.arrays.load_observation(reply.structuredContent["result"]["data"]["rgb"]["ref"])
    assert obs.rgb.tobytes() == station.rgb.tobytes()
    assert obs.depth.tobytes() == station.depth.tobytes()


def test_rgb_archive_and_preview_keep_capture_pixels(station, tmp_path):
    from PIL import Image

    b = PyRobotBridge(PyRobotSession(station.robot), log_dir=tmp_path)
    try:
        preview = b.call("cap_sdk__capture", {"camera": "head"}).content[-1]
        reply = b.call(
            "cap_run_program",
            {
                "code": """shot = pyrobot.capture('head')
pixels = shot.data.rgb
pixels += 100
result = pixels"""
            },
        )
        assert reply.content[-1] == preview
        assert_array(b, reply.structuredContent["result"], station.rgb + 100)
        (path,) = b.recorder.images_dir.glob("0002_*.png")
        with Image.open(path) as image:
            np.testing.assert_array_equal(image, station.rgb)
    finally:
        b.arrays.close()


def test_preview_failure_preserves_calls_and_remaining_images(station, tmp_path, monkeypatch):
    from cap_harness.agent import mcp

    encode = Mock(wraps=mcp._encode_jpeg, side_effect=[OSError("JPEG failed"), DEFAULT])
    monkeypatch.setattr(mcp, "_encode_jpeg", encode)
    b = PyRobotBridge(PyRobotSession(station.robot, allow_motion=True), log_dir=tmp_path)
    try:
        reply = b.call(
            "cap_run_program",
            {
                "code": """action = pyrobot.set_gripper(0.031, 'left')
first = pyrobot.capture('head')
second = pyrobot.capture('head')
result = [action, first, second]"""
            },
        )
        value = reply.structuredContent
        assert value == json.loads(reply.content[0].text)
        assert value["ok"] and not reply.isError and not value["motion_locked"]
        assert len(station.commands) == 1 and value["result"][0]["success"]
        assert len(value["calls"]) == 3 and all(c["ok"] for c in value["calls"])
        assert value["preview_error"] == {"head (call 2, t=1)": "OSError: JPEG failed"}
        assert "call 3" in reply.content[1].text and reply.content[2].type == "image"
        event = json.loads(b.recorder.events_path.read_text())
        assert event["preview_error"] == value["preview_error"] and len(event["image_files"]) == 2
        assert_array(b, value["result"][1]["data"]["rgb"], station.rgb)
    finally:
        b.arrays.close()


def test_recorder_and_array_io_failure_isolation(station, tmp_path):
    # 1. Debug log write failure must not override a successful gripper motion.
    b = PyRobotBridge(PyRobotSession(station.robot, allow_motion=True), log_dir=tmp_path / "log-io")
    try:
        assert b.recorder is not None
        (b.recorder.root / "events.jsonl").mkdir()
        reply = policy(b, 'result = pyrobot.set_gripper(0.023, "left")')
        assert station.width == pytest.approx(0.023)
        assert reply["ok"]
        assert reply["calls"] == [{"tool": "pyrobot.set_gripper", "ok": True}]
        assert "IsADirectoryError" in reply["logging_error"]
    finally:
        b.arrays.close()

    # 2. Array export failure reports ok=False with explicit prefix while preserving SDK calls.
    b2 = PyRobotBridge(
        PyRobotSession(station.robot, allow_motion=True), log_dir=tmp_path / "arr-io"
    )
    try:
        assert b2.recorder is not None
        arr_dir = b2.recorder.root / "arrays"
        arr_dir.rmdir()
        arr_dir.write_text("not a dir", encoding="utf-8")
        reply2 = policy(
            b2, 'g = pyrobot.set_gripper(0.031, "left")\nresult = pyrobot.capture("head")'
        )
        assert station.width == pytest.approx(0.031)
        assert not reply2["ok"]
        assert reply2["error"].startswith("array export failed after SDK calls:")
        assert [c["tool"] for c in reply2["calls"]] == [
            "pyrobot.set_gripper",
            "pyrobot.capture",
        ]
        assert all(c["ok"] for c in reply2["calls"])
    finally:
        b2.arrays.close()


def test_active_observation(station, native):
    station.caps["supported_apis"].append("observe_area")
    station.caps["cameras"][0].update(name="left_wrist", active_observation=True)
    assert policy(native, "result = pyrobot.get_capabilities()")["ok"]
    graph = native.call("get_capability_graph").structuredContent["sdk_policy"]
    assert "Observation.camera_pose" in graph["methods"]["observe_area"]
    direct = native.call(
        "cap_sdk__observe_area",
        {
            "camera": "left_wrist",
            "duration_s": 1.5,
            "camera_pose": station.pose,
        },
    )
    assert not direct.isError, direct
    assert any(block.type == "image" for block in direct.content)
    frame = direct.structuredContent["result"]["data"]
    assert frame["camera"] == "left_wrist" and frame["camera_pose"] == station.pose
    assert_array(native, frame["depth"], station.depth)
    assert_array(native, frame["rgb"], station.rgb)
    assert station.commands == [dict(camera="left_wrist", duration_s=1.5, camera_pose=station.pose)]
    reply = native.call(
        "cap_run_program",
        dict(
            code="""shot = pyrobot.observe_area(
    "left_wrist", 2, target_point=Vec3(0.1, 0.2, 0.3), azimuth=0, elevation=0.2, distance=0.4, roll=-0.1)
result = shot"""
        ),
    )
    assert not reply.isError, reply
    assert any(block.type == "image" for block in reply.content)
    assert station.commands[-1] == dict(
        camera="left_wrist",
        duration_s=2,
        target_point=dict(x=0.1, y=0.2, z=0.3),
        azimuth=0,
        elevation=0.2,
        distance=0.4,
        roll=-0.1,
    )
    assert len(station.observations) == 2
    for path in station.observations:
        assert station.paths.count(("GET", path)) == 1
    assert ("POST", "/robot/capture") not in station.paths
    station.mode = "unknown"
    failed = policy(
        native, 'result=pyrobot.observe_area("left_wrist",1,camera_pose=Pose6D(0,0,0,0,0,0,1))'
    )
    assert failed["backend_error"]["code"] == "MOTION_STATE_UNKNOWN"
    assert failed["motion_locked"] and len(station.commands) == 3
    assert ("GET", list(station.observations)[-1]) not in station.paths


@pytest.mark.parametrize(
    "initial,mode,expected", [(1.0, "normal", 0.35), (1.0, "skipped", 1.0), (None, "skipped", None)]
)
def test_command_success_preserves_measured_opening(station, native, initial, mode, expected):
    station.ratios = {"right": initial}
    station.mode = mode
    value = policy(
        native,
        """command = pyrobot.set_gripper({'opening_ratio': 0.35}, 'right')
state = pyrobot.get_state('right')
result = [command.success, state.data.opening_ratio]""",
    )
    assert value["ok"] and value["result"] == [True, expected]
    assert len(station.commands) == 1


def test_gripper_dual_broadcast_and_s6_feedback(station):
    station.caps["robot_model"] = "agibot_g1"
    station.ratios = {"left": 1.0, "right": None}
    with TestClient(create_app(PyRobotSession(station.robot, allow_motion=True))) as client:

        def tool(name, **args):
            r = client.post(
                "/mcp/",
                headers={"accept": "application/json, text/event-stream"},
                json=dict(
                    jsonrpc="2.0", id=1, method="tools/call", params=dict(name=name, arguments=args)
                ),
            )
            reply = r.json()["result"]
            assert not reply.get("isError"), reply
            return reply["structuredContent"]["result"]

        assert tool("cap_sdk__get_state", arm="right")["data"]["opening_ratio"] is None
        action = ["close", {"opening_ratio": 0.7}]
        assert tool("cap_sdk__set_gripper", arm="dual", action=action)["success"]
        assert station.commands[-1]["action"] == action
        assert tool(
            "cap_run_program",
            code="""s=pyrobot.get_state('dual')
result=[s.data[0].opening_ratio,s.data[1].opening_ratio,s.data[1].gripper_width]""",
        ) == [0.0, 0.7, None]
        assert tool(
            "cap_run_program", code="""result=pyrobot.set_gripper({'opening_ratio':0.25},'left')"""
        )["success"]
        assert station.commands[-1]["action"] == {"opening_ratio": 0.25}
        for action in ("open", "close"):
            assert tool("cap_sdk__set_gripper", action=action, arm="dual")["success"]
            assert station.commands[-1]["action"] == [action, action]


def test_g1_joint_motion_through_tools_and_policy(station):
    station.caps["robot_model"] = "agibot_g1"
    station.caps["supported_apis"].append("move_joint_trajectory")
    assert "move_joint_trajectory" not in PyRobotSession(station.robot).available()
    bridge = PyRobotBridge(PyRobotSession(station.robot, allow_motion=True))
    q = [0.1, -0.2, 0.3, -0.1, 0.5, -0.6, 0.7]
    event = dict(after_waypoint=0, arm="left", action={"opening_ratio": 0.35}, duration_s=0.8)
    args = dict(waypoints=[q], segment_durations_s=[0.4], arm="left")
    pose = dict(target_pose=station.pose, arm="left", duration_s=1.0, joint_reference=q)
    try:
        assert not bridge.call("cap_sdk__move_to_pose", pose).isError
        assert not bridge.call("cap_sdk__move_joint_trajectory", args).isError
        with_hand = dict(args, hand_events=[event])
        assert not bridge.call("cap_sdk__move_joint_trajectory", with_hand).isError
        result = policy(
            bridge,
            f"q = {q}\n"
            "pyrobot.move_to_pose(pyrobot.get_state('left').data.ee_pose, 1., 'left', joint_reference=q)\n"
            f"result = pyrobot.move_joint_trajectory([q], [.4], 'left', hand_events=[{event}])",
        )
        assert result["ok"] and result["result"]["success"]
        assert station.commands == [pose, args, with_hand, pose, with_hand]
        assert station.paths.count(("POST", "/robot/move-joint-trajectory")) == 3
        station.mode = "unknown"
        failure = bridge.call("cap_sdk__move_joint_trajectory", args).structuredContent
        assert failure["backend_error"]["code"] == "MOTION_STATE_UNKNOWN"
        assert (
            failure["motion_locked"] and "move_joint_trajectory" not in bridge.session.available()
        )
    finally:
        bridge.arrays.close()


def test_mujoco_extensions(station):
    from cap_harness.pyrobot import server

    station.caps["robot_model"] = "agibot_g1"
    station.caps["supported_apis"].append("observe_area")
    real = PyRobotSession(station.robot, allow_motion=True)
    assert not {"get_skillhand", "set_skillhand", "get_station"} & real.available()
    for name in ("get_skillhand", "set_skillhand", "get_station"):
        with pytest.raises(ValueError, match="unavailable"):
            real.invoke(name)
    station.bootstrap = {"selected_robot_id": "agibot_g1", "simulation_engine": "mujoco"}
    server._verify_g1_mujoco(station.url, 2)
    session = PyRobotSession(station.robot, g1_mujoco=True)
    assert "get_skillhand" in session.available()
    assert "set_skillhand" not in session.available()
    assert "get_skillhand" not in session.caps.supported_apis
    session = PyRobotSession(station.robot, g1_mujoco=True, allow_motion=True)
    b = PyRobotBridge(session)
    try:
        assert set(
            b.call("get_capability_graph").structuredContent["sdk_policy"]["methods"]
        ) == set(METHODS) - {"get_station", "move_joint_trajectory"}
        angles = {"left": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "right": [0.0] * 6}
        assert b.call("cap_sdk__set_skillhand", dict(targets=angles)).structuredContent["ok"]
        assert station.commands == [dict(targets=angles, duration_s=1.0)]
        assert policy(b, "result=pyrobot.get_skillhand()")["result"]["data"] == angles
        assert policy(b, "result=pyrobot.set_skillhand({'right':[1,2,3,4,5,6]},0.8)")["ok"]
        assert b.call("cap_sdk__get_skillhand", {}).structuredContent["result"]["data"][
            "right"
        ] == [1, 2, 3, 4, 5, 6]
        station.caps["supported_apis"].remove("stop")
        assert policy(b, "result=pyrobot.get_capabilities()")["ok"]
        assert "set_skillhand" not in session.available()
        station.caps["robot_model"] = "ubt_cruzr_s2"
        with pytest.raises(ValueError, match="unexpected robot model"):
            session.invoke("get_capabilities")
        assert session.halted.is_set()
    finally:
        b.arrays.close()


def test_station_feedback_is_opt_in_and_read_only(station):
    station.caps["robot_model"] = "agibot_g1"
    with pytest.raises(ValueError, match="G1 MuJoCo"):
        PyRobotSession(station.robot, enable_station=True)
    default = PyRobotSession(station.robot, g1_mujoco=True)
    assert "get_station" not in default.available()
    assert ("GET", "/scene/station") not in station.paths
    with pytest.raises(RuntimeError, match="Station unavailable"):
        PyRobotSession(station.robot, g1_mujoco=True, enable_station=True)

    station.workcell = dict(scene="flat60", position=[0.23, 0.1, 0.6], held=False, stable_s=0.0)
    session = PyRobotSession(station.robot, g1_mujoco=True, enable_station=True)
    bridge = PyRobotBridge(session)
    try:
        assert not session.capabilities_summary()["motion_enabled"]
        assert "get_station" not in session.caps.supported_apis
        assert (
            "cap_sdk__get_station" in bridge.call("get_capability_graph").structuredContent["tools"]
        )
        station.workcell["held"] = True
        assert (
            bridge.call("cap_sdk__get_station").structuredContent["result"]["data"]
            == station.workcell
        )
        station.workcell["stable_s"] = 0.2345
        r = policy(bridge, "pyrobot.get_capabilities()\nresult = pyrobot.get_station()")
        assert r["ok"] and r["result"]["data"] == station.workcell
        assert not station.commands
    finally:
        bridge.arrays.close()


@pytest.mark.parametrize("engine,model", [("real", "agibot_g1"), ("mujoco", "ubt_cruzr_s2")])
def test_mujoco_reject_before_session(station, monkeypatch, engine, model):
    from cap_harness.pyrobot import server

    station.bootstrap = {"simulation_engine": engine, "selected_robot_id": model}
    monkeypatch.setattr(sys, "argv", ["server", "--backend-url", station.url, "--g1-mujoco"])
    with pytest.raises(SystemExit, match="2"):
        server.main()
    assert station.paths.count(("POST", "/session")) == 1
    assert not station.commands
