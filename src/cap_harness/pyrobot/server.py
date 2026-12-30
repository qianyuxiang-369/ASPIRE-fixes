"""Local MCP server backed by a single, lossless PyRobot SDK session."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager
import http.client
import inspect
import json
from pathlib import Path
import socket
import sys
import time
import traceback
from typing import Any
from urllib.parse import urlsplit

from pyrobot_sdk import Robot, SessionError

from cap_harness.agent import mcp as cap_mcp
from cap_harness.agent.mcp import CapMcpBridge, _object_schema, bridge_transport, create_lifespan

from . import sdk_policy
from .arrays import CHUNK_BYTES, ArrayStore
from .extensions import descriptions, features, provider_revisions
from .native import (
    CONSTRUCTORS,
    RECORD_FIELDS,
    RECORD_TYPES,
    Invocation,
    PyRobotSession,
    binding,
    description,
    policy_signature,
)
from .recorder import RunRecorder


def policy_contract(methods, *, presentation="mcp"):
    """One public API description for live sessions and offline authors."""
    contract = {
        "entry": "cap_run_program(code=...). Check each Result.success before "
        "dependent calls. Outer ok requires all SDK calls to succeed, even for "
        "handled errors. A preview_error only affects the JPEG. "
        "Preserve errors and stop on invalid sessions. Check "
        "nullable fields in record_types even after success. Missing depth means "
        "no ratio (None), not 0. Assign result on every path. A top-level default is valid.",
        "syntax": "Use constructors by bare name, without a module prefix. "
        "Assign to variables only. Build new lists/dicts with literals. "
        "Arrays support .T and .astype(dtype, *, copy=True) for numbers and booleans. "
        "No item/field writes, .append(), .tolist(), other methods, imports or "
        "comprehensions or generators. Use list(array_slice) or np.asarray(x, dtype=...) "
        "and only listed functions, np.*, np.linalg.* and pyrobot.*. "
        f"Use if/else and for i in range(...) ({sdk_policy.MAX_ITERATIONS} total iterations). "
        "Use Python True/False/None. Preflight checks syntax, unbound names and "
        "SDK, constructor and np.linalg signatures. "
        "Runtime errors can follow successful actions. Check calls before recovery.",
        "methods": {n: description(n) for n in sorted(methods)},
        "constructors": [
            n + policy_signature(inspect.signature(c)) for n, c in CONSTRUCTORS.items()
        ],
        "record_fields": RECORD_FIELDS,
        "record_types": RECORD_TYPES,
        "numpy": sorted(
            list(sdk_policy.NUMPY)
            + list(sdk_policy.NUMPY_CONSTANTS)
            + [f"linalg.{k}" for k in sdk_policy.NUMPY_LINALG]
        ),
        "builtins": sorted(sdk_policy.BUILTINS) + ["range", *sdk_policy.LOADERS],
        "arrays": "Return the complete Observation or its Result for reuse. "
        "In a later policy pass that observation's MCP rgb.ref string to "
        "obs = load_observation(ref). This returns the original Observation "
        "directly, without a new capture. Use obs.intrinsics and obs.camera_pose "
        "with obs.rgb and obs.depth. Never transcribe calibration numbers. "
        "For individual arrays use load_array(ref). Only MCP replies have refs. "
        "Check preview picks against original obs.rgb[v, u] before using obs.depth[v, u].",
        "motion": "SDK uses native units and constraints (base_link, metres, radians, "
        "seconds, XYZW quaternions). S6 opening_ratio is unitless. "
        "observe_area moves the arm. Verify the target with measured feedback "
        "before dependent actions or restoration. Missing feedback leaves it unverified. "
        "After SDK failure only reads and stop remain available in this policy. "
        "Return the error and reassess before any new motion.",
    }
    # Preserve the original inline signatures in the unguided control.
    contract.update(
        descriptions(
            grouped=presentation == "directory",
            signature=str if presentation == "inline" else policy_signature,
        )
    )
    return contract


class PyRobotBridge(CapMcpBridge):
    """Expose PyRobot SDK methods and local Python policies over MCP without loss."""

    def __init__(self, session: PyRobotSession, *, log_dir: str | Path | None = None):
        self.session = session
        self.recorder = (
            RunRecorder(
                Path(log_dir),
                {
                    "allow_motion": session.allow_motion,
                    "expected_model": session.expected_model,
                    "capabilities": session.capabilities_summary(),
                    **features(),
                    "provider_revisions": provider_revisions(),
                },
            )
            if log_dir is not None
            else None
        )
        self.arrays = ArrayStore(
            persist_dir=self.recorder.arrays_dir if self.recorder is not None else None
        )

    def tool_specs(self) -> list[Any]:
        from mcp.types import Tool

        specs = [
            Tool(
                name="get_capability_graph",
                description="Read cached capabilities, last session status, SDK tools and policy schema.",
                inputSchema=_object_schema(),
            ),
            Tool(
                name="cap_run_program",
                description=(
                    "Read the MCP tool get_capability_graph for sdk_policy syntax and signatures. "
                    "Run Python with pyrobot.* SDK calls, raw arrays, listed np functions, "
                    "if/else and for i in range(...). Only .astype() as an array method. "
                    "Reuse a previous Observation via load_observation(rgb_ref). "
                    "Check Result.success and feedback before dependent actions. An SDK failure "
                    "blocks further motion in this policy. Assign result on every path."
                ),
                inputSchema=_object_schema(
                    {
                        "code": {"type": "string", "maxLength": sdk_policy.MAX_CODE},
                    },
                    required=("code",),
                ),
            ),
        ]
        for method in sorted(self.session.available()):
            specs.append(
                Tool(
                    name="cap_sdk__" + method,
                    description="Native SDK. Returns Result(success, data, error). "
                    + description(method),
                    inputSchema=binding(method)[2],
                )
            )
        specs.append(
            Tool(
                name="cap_read_array",
                description="Read original C-order array bytes by session ref, as base64. "
                "Use load_array(ref) in SDK policies for local numerical access.",
                inputSchema=_object_schema(
                    {
                        "ref": {"type": "string"},
                        "offset": {"type": "integer", "minimum": 0, "default": 0},
                        "length": {"type": "integer", "minimum": 1, "maximum": CHUNK_BYTES},
                    },
                    required=("ref",),
                ),
            )
        )
        return specs

    def call(self, name: str, arguments: Mapping[str, Any] | None = None) -> Any:
        from jsonschema import validate
        from mcp.server.lowlevel.server import request_ctx
        from mcp.types import CallToolResult, TextContent

        try:
            args = dict(arguments or {})
            spec = next((s for s in self.tool_specs() if s.name == name), None)
            if spec is None:
                raise ValueError(f"unknown tool {name!r}")
            validate(args, spec.inputSchema)
            started = time.monotonic()
            value, frames = self._dispatch(name, args)
        except Exception as exc:
            value, previews = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, []
        else:
            previews = self._previews(frames, value)
            activity = value.pop("_activity", None)
            if self.recorder is not None:
                try:
                    self.recorder.record(
                        tool=name,
                        args=args,
                        value=value,
                        frames=frames,
                        elapsed_s=time.monotonic() - started,
                        activity=activity,
                    )
                except Exception as exc:
                    msg = f"{type(exc).__name__}: {exc}"
                    print(f"pyrobot recorder write failed: {msg}", file=sys.stderr)
                    value["logging_error"] = msg

        value = cap_mcp._jsonable(value)
        # Codex 0.177 prefers structuredContent and drops sibling image blocks.
        # The first text block already contains the full JSON result.
        ctx = request_ctx.get(None)
        content_only = (
            previews
            and ctx is not None
            and ctx.request is not None
            and ctx.request.headers.get("x-aspire-image-mode") == "content"
        )
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(value)), *previews],
            structuredContent=None if content_only else value,
            isError=value["ok"] is False,
        )

    def _run_sdk(self, name: str, args: dict[str, Any]):
        invocation = Invocation(self.session)
        try:
            if name == "cap_run_program":
                result = sdk_policy.execute(
                    args["code"], invocation, self.arrays, overlays=self.recorder is not None
                )
            else:
                method = name.removeprefix("cap_sdk__")
                model = binding(method)[1]
                result = invocation.call(method, **dict(model.model_validate(args)))
            try:
                exported = self.arrays.export(result)
            except Exception as exc:
                value = {
                    "ok": False,
                    "error": f"array export failed after SDK calls: {type(exc).__name__}: {exc}",
                }
            else:
                value = {
                    "ok": all(c["ok"] for c in invocation.calls),
                    "result": exported,
                }
        except Exception as exc:
            error = str(exc)
            for frame, line in traceback.walk_tb(exc.__traceback__):
                if frame.f_code.co_filename == sdk_policy.POLICY_FILE:
                    error = f"line {line}: {type(exc).__name__}: {exc}"
                    break
            value = {"ok": False, "error": error}
        value["calls"] = invocation.calls
        if invocation.activity:
            value["_activity"] = invocation.activity
        value["motion_locked"] = self.session.halted.is_set()
        for call in invocation.calls:
            if "error" in call:
                value["backend_error"] = call["error"]
        return value, invocation.frames

    def _dispatch(self, name: str, args: dict[str, Any]):
        if name == "get_capability_graph":
            value: dict[str, Any] = {
                "ok": True,
                "capabilities": self.session.capabilities_summary(),
                "tools": {s.name: s.description for s in self.tool_specs()},
                "sdk_policy": policy_contract(self.session.available()),
            }
            frames: dict[str, Any] = {}
        elif name == "cap_sdk__stop":
            value, frames = self._run_sdk("cap_sdk__stop", {})
            value["motion_enabled"] = self.session.capabilities_summary()["motion_enabled"]
        elif name == "cap_read_array":
            value, frames = {"ok": True, "result": self.arrays.read(**args)}, {}
        else:
            value, frames = self._run_sdk(name, args)
        value["session_status"] = self.session.session_status
        return value, frames

    @staticmethod
    def _previews(frames, value):
        """A failed optional JPEG must never hide completed SDK calls."""
        from mcp.types import ImageContent, TextContent

        previews = []
        for camera, frame in frames.items():
            try:
                height, width = frame.shape[:2]
                image = ImageContent(
                    type="image",
                    data=cap_mcp._encode_jpeg(frame, max_side=max(height, width)),
                    mimeType="image/jpeg",
                )
            except Exception as exc:
                value.setdefault("preview_error", {})[camera] = f"{type(exc).__name__}: {exc}"
                continue
            label = f"camera: {camera} | original {width}x{height} (u=column, v=row)"
            previews.extend((TextContent(type="text", text=label), image))
        return previews


def create_app(
    session: PyRobotSession,
    *,
    log_dir: str | Path | None = None,
    on_shutdown: Callable[[], None] | None = None,
):
    from fastapi import FastAPI
    from starlette.routing import Mount

    bridge = PyRobotBridge(session, log_dir=log_dir)
    manager, endpoint = bridge_transport(bridge)

    @asynccontextmanager
    async def lifespan(app):
        try:
            async with create_lifespan(manager)(app):
                yield
        finally:
            try:
                outcome = session.shutdown()
                if outcome is not None and bridge.recorder is not None:
                    try:
                        bridge.recorder.record_shutdown(outcome)
                    except Exception as exc:
                        print(
                            f"pyrobot recorder shutdown write failed: {type(exc).__name__}: {exc}",
                            file=sys.stderr,
                        )
            finally:
                try:
                    bridge.arrays.close()
                finally:
                    if on_shutdown is not None:
                        try:
                            on_shutdown()
                        except Exception as exc:
                            print(
                                f"pyrobot shutdown cleanup failed: {type(exc).__name__}: {exc}",
                                file=sys.stderr,
                            )

    app = FastAPI(lifespan=lifespan)
    app.router.routes.append(Mount("/mcp", app=endpoint))

    @app.get("/health")
    def health():
        caps = session.capabilities_summary()
        status = session.session_status
        return {
            "ok": status["state"] != "invalid",
            "service_ok": True,
            "session_status": status,
            "backend": "pyrobot",
            "robot_model": session.caps.robot_model,
            "sdk_version": caps["sdk_version"],
            "g1_mujoco": caps["g1_mujoco"],
            "motion_enabled": caps["motion_enabled"],
            "motion_locked": caps["motion_locked"],
            "log_dir": str(bridge.recorder.root) if bridge.recorder is not None else None,
        }

    return app


def run_server(
    session: PyRobotSession,
    *,
    host: str = "127.0.0.1",
    port: int = 8223,
    listen_fd: int | None = None,
    log_dir: str | Path | None = None,
    on_shutdown: Callable[[], None] | None = None,
) -> None:
    import uvicorn

    class _PyRobotServer(uvicorn.Server):
        def handle_exit(self, sig: int, frame: Any) -> None:
            session.begin_shutdown()
            super().handle_exit(sig, frame)

    app = create_app(session, log_dir=log_dir, on_shutdown=on_shutdown)
    server = _PyRobotServer(uvicorn.Config(app, host=host, port=port))
    if listen_fd is None:
        server.run()
    else:
        with socket.socket(fileno=listen_fd) as sock:
            server.run(sockets=[sock])


def _verify_g1_mujoco(url: str, timeout: float) -> None:
    """Follow the SDK simulation example before opening the exclusive session."""
    target = urlsplit(url)
    if (
        target.scheme not in ("http", "https")
        or not target.hostname
        or target.query
        or target.fragment
    ):
        raise ValueError("Expected an HTTP(S) backend URL")
    connection = (
        http.client.HTTPSConnection if target.scheme == "https" else http.client.HTTPConnection
    )
    conn = connection(target.netloc, timeout=timeout)
    try:
        conn.request("GET", target.path.rstrip("/") + "/api/v1/bootstrap?workbench=1")
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"MuJoCo bootstrap returned HTTP {response.status}")
        info = json.load(response)
    finally:
        conn.close()
    if (
        not isinstance(info, dict)
        or info.get("simulation_engine") != "mujoco"
        or info.get("selected_robot_id") != "agibot_g1"
    ):
        raise ValueError("Expected a G1 MuJoCo backend")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-url", required=True)
    parser.add_argument(
        "--expected-model",
        default=None,
        help="Optional robot_model check on startup and capability refresh",
    )
    parser.add_argument(
        "--g1-mujoco",
        action="store_true",
        help="Verify the G1 MuJoCo backend and enable its separate skillhand extensions",
    )
    parser.add_argument(
        "--enable-station",
        action="store_true",
        help="Expose simulator ground truth via get_station (requires --g1-mujoco and a station)",
    )
    address = parser.add_mutually_exclusive_group()
    address.add_argument("--port", type=int, default=8223)
    address.add_argument(
        "--listen-fd", type=int, help="Inherit a bound socket from the local experiment runner"
    )
    parser.add_argument(
        "--allow-motion",
        action="store_true",
        help="Enable authorized SDK motions including active observation, scan and simulated hands",
    )
    parser.add_argument("--timeout-s", type=float, default=10.0)
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Optional directory to persist policies, MCP events, RGB PNGs and raw .npy arrays",
    )
    args = parser.parse_args()
    if args.enable_station and not args.g1_mujoco:
        parser.error("--enable-station requires --g1-mujoco")
    if args.g1_mujoco:
        try:
            _verify_g1_mujoco(args.backend_url, args.timeout_s)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            parser.error(f"G1 MuJoCo verification failed: {exc}")
    with Robot(args.backend_url, timeout_s=args.timeout_s) as robot:
        session = PyRobotSession(
            robot,
            allow_motion=args.allow_motion,
            expected_model=args.expected_model,
            g1_mujoco=args.g1_mujoco,
            enable_station=args.enable_station,
        )
        run_server(
            session,
            host="127.0.0.1",
            port=args.port,
            listen_fd=args.listen_fd,
            log_dir=args.log_dir,
            on_shutdown=robot.close,
        )


if __name__ == "__main__":
    try:
        main()
    except SessionError as exc:
        raise SystemExit(f"PyRobot session failed: {exc}") from exc
