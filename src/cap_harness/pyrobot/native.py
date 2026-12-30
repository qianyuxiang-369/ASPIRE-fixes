"""Lossless PyRobot SDK session and JSON bindings. The SDK owns the wire protocol."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, fields, is_dataclass
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import version
import inspect
import sys
import threading

from pydantic import ConfigDict, create_model
import pyrobot_sdk as sdk

SDK_VERSION = version("pyrobot-sdk")
# The backend reports lost sessions differently on operation status and stop.
_SESSION_REJECTIONS = {
    ("ROBOT_NOT_READY", "Session closed"),
    ("ROBOT_NOT_READY", "Session expired"),
    ("ROBOT_NOT_READY", "No matching session"),
    ("MOTION_STATE_UNKNOWN", "Session expired during operation"),
    ("MOTION_STATE_UNKNOWN", "No matching session"),
}
MUJOCO_EXTENSIONS = frozenset({"get_skillhand", "set_skillhand", "get_station"})
METHODS = {
    "get_capabilities": "Live SDK RobotCapabilities. Read g1_mujoco, motion_enabled and "
    "motion_locked from get_capability_graph.capabilities only.",
    "get_state": "Joint positions, ee_pose (base_link XYZW), timestamp. Optional "
    "gripper_width (S2 metres) or opening_ratio (S6, 0 closed to 1 open). "
    "A custom finger pose may have no overall opening_ratio.",
    "get_raw_wrench": "Raw force, torque, frame_id and optional timestamp. No compensation.",
    "capture": "RGB uint8 HxWx3, aligned optional depth float32 metres (NaN invalid), "
    "optional intrinsics and camera_pose, camera and timestamp.",
    "get_scene_point_cloud": "Last successful scan in this session. "
    "For closed bounds use bbox=BBox3D((xmin,ymin,zmin), (xmax,ymax,zmax)). "
    "base_link xyz float32 Nx3 metres and optional rgb uint8. May be stale after motion.",
    "stop": "Stop via this Robot. Interrupts any other running policy's subsequent motions.",
    "move_to_pose": "Motion. Absolute Pose6D in base_link (m, XYZW), positive duration_s. "
    "Optional joint_reference: G1 single arm only, 7 joint angles (rad) in joint_names "
    "order. The backend verifies the solution against the reference and target pose.",
    "move_by_pose": "Motion. DeltaPose6D in base_link (m, rotation vector rad). Repeats add up.",
    "move_joint_trajectory": "Motion. One G1 single-arm operation (left or right). "
    "1-1000 absolute waypoints, each with 7 angles (rad) in joint_names order, one duration "
    "(0.2-30 s) per waypoint. Optional hand_events require set_gripper. Up to 32 "
    "events with strictly increasing zero-based after_waypoint, same arm, action "
    "('open', 'close' or {'opening_ratio': r}) and duration_s (0.2-10). "
    "The arm waits for hand feedback at each event.",
    "set_gripper": "Motion. Use for whole-hand gestures and grasp extent. 'open', 'close', "
    "S2 width (m) or S6 {'opening_ratio': r} (0 closed to 1 open). Verify the requested "
    "extent with get_state before restoring. Only 'open' and 'close' broadcast for dual.",
    "observe_area": "Arm motion, then a new Observation as in capture. Check camera "
    "active_observation. For a relative view, offset that camera's Observation.camera_pose "
    "in base_link, never ArmState.ee_pose. Supply camera_pose OR target_point (Vec3), "
    "azimuth and elevation (rad), optional distance (m) and roll (rad). No automatic return.",
    "get_station": "G1 MuJoCo station feedback. Simulator ground truth: scene, source, "
    "position, target (base_link metres), held, lift, transfer, place and stable_s.",
    "get_skillhand": "G1 MuJoCo only. Dictionary of S6 hand joint feedback (rad).",
    "set_skillhand": "G1 MuJoCo. Only for specified finger poses. Joint angles cannot verify "
    "grasp extent. Map left and/or right to six angles in radians "
    "(thumb flexion, index, middle, ring, little, thumb rotation).",
    "start_global_scan": "May move waist and head. Optional angular ranges/steps in radians. "
    "Keep base stationary. Check success before reading cloud. Failure may leave old scene.",
}
MOTIONS = frozenset(
    {
        "move_to_pose",
        "move_by_pose",
        "move_joint_trajectory",
        "set_gripper",
        "start_global_scan",
        "observe_area",
        "set_skillhand",
    }
)
CONSTRUCTORS = {cls.__name__: cls for cls in (sdk.Pose6D, sdk.DeltaPose6D, sdk.Vec3, sdk.BBox3D)}
RECORD_TYPES = {
    name: {
        f.name: inspect.formatannotation(f.type)
        .replace("pyrobot_sdk.types.", "")
        .replace("numpy.", "np.")
        .replace("Optional[~T]", "T | None")
        for f in fields(getattr(sdk, name))
    }
    for name in sdk.__all__
    if is_dataclass(getattr(sdk, name))
}
RECORD_FIELDS = {name: list(types) for name, types in RECORD_TYPES.items()}
SDK_FIELDS = frozenset(field for names in RECORD_FIELDS.values() for field in names)


@lru_cache
def binding(name: str):
    """Derive MCP inputs from the installed Robot method, including nested dataclasses."""
    signature = inspect.signature(getattr(sdk.Robot, name))
    params = list(signature.parameters.values())[1:]
    signature = signature.replace(parameters=params)
    model = create_model(
        name + "Arguments",
        __config__=ConfigDict(extra="forbid"),
        **{
            p.name: (p.annotation, ... if p.default is inspect.Parameter.empty else p.default)
            for p in params
        },
    )
    schema = model.model_json_schema()
    for definition in schema.get("$defs", {}).values():
        if definition.get("type") == "object":
            definition["additionalProperties"] = False
    return signature, model, schema


def policy_signature(signature) -> str:
    """Use the record names in the policy catalog instead of import paths."""
    text = str(signature)
    for prefix in (
        "pyrobot_sdk.types.",
        "cap_harness.contracts.",
        "cap_harness.pyrobot.scene.",
        "cap_harness.pyrobot.planning.",
    ):
        text = text.replace(prefix, "")
    return text


def description(name: str) -> str:
    signature, _, _ = binding(name)
    text = f"pyrobot.{name}{policy_signature(signature)}  {METHODS[name]}"
    if "arm" in signature.parameters and name != "move_joint_trajectory":
        text += " arm='left'/'right'/'dual'. Dual lists use [left, right]."
    return text


class _InvalidSession(RuntimeError):
    """The session already failed, so the requested SDK call was never sent."""


class PyRobotSession:
    """Thin capability-aware wrapper over a caller-owned sdk.Robot."""

    def __init__(
        self,
        robot: sdk.Robot,
        *,
        allow_motion: bool = False,
        expected_model: str | None = None,
        g1_mujoco: bool = False,
        enable_station: bool = False,
    ):
        if enable_station and not g1_mujoco:
            raise ValueError("Station feedback requires G1 MuJoCo")
        self.robot = robot
        self.allow_motion = allow_motion
        self.expected_model = expected_model or None
        self.g1_mujoco = g1_mujoco
        self._extensions = (
            MUJOCO_EXTENSIONS if enable_station else MUJOCO_EXTENSIONS - {"get_station"}
        )
        self.halted = threading.Event()
        self.stop_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._motion_lock = threading.Lock()
        self.epoch = object()
        self._stopping = False
        self._active_motions = 0
        self._shutdown_started = threading.Event()
        self._shutdown_thread: threading.Thread | None = None
        self._shutdown_stop_outcome: dict | None = None
        initial = robot.get_capabilities()
        if not initial.success:
            raise RuntimeError(f"{initial.error.code}: {initial.error.message}")
        self._status = {}
        self._observe(initial)
        self.refresh(initial.data)
        if enable_station:
            # The optional station route is absent from the standard capability list.
            probe = robot.get_station()
            if not probe.success:
                raise RuntimeError(
                    f"Station unavailable: {probe.error.code}: {probe.error.message}"
                )

    @property
    def session_status(self) -> dict:
        """Last SDK observation, never a live probe or a heartbeat guarantee."""
        with self._state_lock:
            return self._status.copy()

    def _observe(self, result: sdk.Result) -> None:
        # Only an explicit rejection of this session is terminal. Other
        # ROBOT_NOT_READY errors and transport failures may be transient.
        with self._state_lock:
            if self._status.get("state") == "invalid":
                return
            status = {
                "state": "last_success" if result.success else "unknown",
                "observed_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            if not result.success:
                error = result.error
                status["error_code"] = error.code
                if error.code == "INTERVENTION_REQUIRED":
                    self.halted.set()
                elif (error.code, error.message) in _SESSION_REJECTIONS:
                    status.update(state="invalid", message=error.message)
                    self.halted.set()
            self._status = status

    def refresh(self, caps: sdk.RobotCapabilities) -> None:
        if (self.expected_model and caps.robot_model != self.expected_model) or (
            self.g1_mujoco and caps.robot_model != "agibot_g1"
        ):
            self.halted.set()
            raise ValueError(f"unexpected robot model {caps.robot_model!r}")
        with self._state_lock:
            # The policy keeps the SDK object and may mutate its nested lists.
            self.caps = deepcopy(caps)
            # The SDK lists standard APIs only. Never infer simulation from the model ID.
            self.apis = frozenset(caps.supported_apis) - MUJOCO_EXTENSIONS
            if self.g1_mujoco:
                self.apis |= self._extensions

    def available(self) -> set[str]:
        with self._state_lock:
            apis = self.apis
            stopping = self._stopping
        motion_ok = (
            self.allow_motion and "stop" in apis and not self.halted.is_set() and not stopping
        )
        return {
            name
            for name in METHODS
            if (name == "get_capabilities" or name in apis) and (name not in MOTIONS or motion_ok)
        }

    def capabilities_summary(self) -> dict:
        with self._state_lock:
            caps = self.caps
        return {
            **asdict(caps),
            "sdk_version": SDK_VERSION,
            "g1_mujoco": self.g1_mujoco,
            "motion_enabled": bool(MOTIONS & self.available()),
            "motion_locked": self.halted.is_set(),
        }

    def invoke(self, name: str, *args, _epoch: object | None = None, **kwargs):
        if name == "stop":
            return self._invoke_stop()[0]
        if self.session_status["state"] == "invalid":
            raise _InvalidSession(
                "PyRobot session invalid. Check backend before restarting the service."
            )
        if name in MOTIONS:
            return self._invoke_motion(name, _epoch, args, kwargs)
        if name != "get_capabilities" and name not in self.apis:
            raise ValueError(f"unavailable or locked SDK method {name}")
        result = getattr(self.robot, name)(*args, **kwargs)
        self._observe(result)
        if result.success and name == "get_capabilities":
            self.refresh(result.data)
        return result

    def _invoke_stop(self, caller_epoch: object | None = None):
        if "stop" not in self.apis:
            raise ValueError("unavailable or locked SDK method stop")
        with self.stop_lock:
            with self._state_lock:
                self._stopping = True
                new_epoch = object()
                keep_caller = caller_epoch is not None and caller_epoch is self.epoch
                self.epoch = new_epoch
            result = None
            try:
                result = self.robot.stop()
                self._observe(result)
                return result, (new_epoch if keep_caller else None)
            finally:
                with self._state_lock:
                    if result is None or not result.success:
                        self.halted.set()
                    self._stopping = False

    def _invoke_motion(self, name: str, expected_epoch: object | None, args, kwargs):
        # Serialize motion admission and post-return halt latching without blocking reads or stop.
        if not self._motion_lock.acquire(blocking=False):
            with self._state_lock:
                if expected_epoch is not None and expected_epoch is not self.epoch:
                    raise RuntimeError("external stop interrupted this policy")
                if self.halted.is_set() or self._stopping:
                    raise ValueError(f"unavailable or locked SDK method {name}")
            return sdk.Result(
                False,
                error=sdk.RobotError("ROBOT_BUSY", "Another operation is active"),
            )
        try:
            with self._state_lock:
                if expected_epoch is not None and expected_epoch is not self.epoch:
                    raise RuntimeError("external stop interrupted this policy")
                if (
                    not self.allow_motion
                    or self.halted.is_set()
                    or self._stopping
                    or "stop" not in self.apis
                    or name not in self.apis
                ):
                    raise ValueError(f"unavailable or locked SDK method {name}")
                self._active_motions += 1
            try:
                result = getattr(self.robot, name)(*args, **kwargs)
                self._observe(result)
            except Exception:
                self.halted.set()
                raise
            finally:
                with self._state_lock:
                    self._active_motions -= 1
            if not result.success and result.error.code == "MOTION_STATE_UNKNOWN":
                self.halted.set()
            return result
        finally:
            self._motion_lock.release()

    def _send_shutdown_stop(self) -> None:
        try:
            result = self.robot.stop()
        except Exception as exc:
            outcome = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            print(f"pyrobot shutdown stop failed: {outcome['error']}", file=sys.stderr)
        else:
            if not result.success:
                outcome = {"ok": False, "backend_error": asdict(result.error)}
                print(
                    f"pyrobot shutdown stop failed: {result.error.code}: {result.error.message}",
                    file=sys.stderr,
                )
            else:
                outcome = {"ok": True}
        self._shutdown_stop_outcome = outcome

    def begin_shutdown(self) -> None:
        """Immediately block new motions and stop any in-flight motion (safe on SIGINT)."""
        self.halted.set()
        self.epoch = object()
        if self._active_motions > 0 and "stop" in self.apis and not self._shutdown_started.is_set():
            self._shutdown_started.set()
            thread = threading.Thread(
                target=self._send_shutdown_stop,
                name="pyrobot-shutdown-stop",
                daemon=True,
            )
            self._shutdown_thread = thread
            thread.start()

    def shutdown(self) -> dict | None:
        """Stop an in-flight motion on server shutdown without issuing idle stops."""
        self.begin_shutdown()
        thread = self._shutdown_thread
        if thread is not None:
            thread.join(timeout=5.0)
            if thread.is_alive():
                self._shutdown_stop_outcome = {"ok": False, "error": "shutdown stop timed out"}
                print("pyrobot shutdown stop timed out after 5.0s", file=sys.stderr)
        return self._shutdown_stop_outcome


class Invocation:
    """Request-local trace and RGB previews. SDK Result objects stay intact in Python."""

    def __init__(self, session: PyRobotSession):
        self.session = session
        self.epoch = session.epoch
        self.calls: list[dict] = []
        self.activity: list[dict] = []
        self.frames: dict[str, object] = {}

    def call(self, name: str, *args, **kwargs):
        if name in MOTIONS and any(not c["ok"] for c in self.calls):
            raise RuntimeError(
                f"Policy interrupted before {name} after an SDK failure. "
                "Check calls and feedback before planning recovery in a new policy."
            )
        trace: dict = {"tool": "pyrobot." + name, "ok": False}
        self.calls.append(trace)
        if name == "stop":
            result, next_epoch = self.session._invoke_stop(caller_epoch=self.epoch)
            if next_epoch is not None:
                self.epoch = next_epoch
        else:
            try:
                result = self.session.invoke(name, *args, _epoch=self.epoch, **kwargs)
            except _InvalidSession:
                self.calls.pop()
                raise
        trace["ok"] = result.success
        if not result.success:
            trace["error"] = asdict(result.error)
        elif name in ("capture", "observe_area") and result.data.rgb.size:
            frame = result.data
            # Snapshot the preview and PNG before policy-side in-place operations.
            label = f"{frame.camera} (call {len(self.calls)}, t={frame.timestamp})"
            self.frames[label] = frame.rgb.copy()
        return result
