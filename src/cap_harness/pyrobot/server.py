"""Local MCP server backed by a single, lossless PyRobot SDK session."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager
import inspect
from pathlib import Path
import sys
import time
from typing import Any

from pyrobot_sdk import Robot, SessionError

from cap_harness.agent.mcp import (
    CapMcpBridge,
    _object_schema,
    bridge_transport,
    create_lifespan,
)

from . import sdk_policy
from .arrays import CHUNK_BYTES, ArrayStore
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
                    "Run a local Python policy using native pyrobot.* calls, SDK Result(success, "
                    "data, error), typed SDK dataclasses, raw NumPy arrays, np, if/else and "
                    "bounded for loops. End with result = ... at top level or in every final "
                    "if/else branch. Example: s = pyrobot.get_state('dual')\nresult = s"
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
        from mcp.server.lowlevel.server import request_ctx

        reply = super().call(name, arguments)
        # Codex 0.177 prefers structuredContent and drops sibling image blocks.
        # The first text block already contains the full JSON result.
        ctx = request_ctx.get(None)
        if (
            ctx is not None
            and ctx.request is not None
            and ctx.request.headers.get("x-aspire-image-mode") == "content"
            and any(block.type == "image" for block in reply.content)
        ):
            reply.structuredContent = None
        return reply

    def _run_sdk(self, name: str, args: dict[str, Any]):
        invocation = Invocation(self.session)
        try:
            if name == "cap_run_program":
                result = sdk_policy.execute(args["code"], invocation, self.arrays)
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
            value = {"ok": False, "error": str(exc)}
        value["calls"] = invocation.calls
        value["motion_locked"] = self.session.halted.is_set()
        for call in invocation.calls:
            if "error" in call:
                value["backend_error"] = call["error"]
        return value, invocation.frames

    def _dispatch(self, name: str, args: dict[str, Any]):
        started = time.monotonic()
        if name == "get_capability_graph":
            value: dict[str, Any] = {
                "ok": True,
                "capabilities": self.session.capabilities_summary(),
                "tools": {s.name: s.description for s in self.tool_specs()},
                "sdk_policy": {
                    "entry": "cap_run_program(code=...). Check each Result.success before "
                    "dependent calls. Preserve errors and stop on invalid sessions. Check "
                    "nullable fields in record_types even after success. Missing depth means "
                    "no ratio (None), not 0. End with result = ... in the requested format "
                    "at top level or in every final if/else branch.",
                    "syntax": "Use constructors by bare name, without a module prefix. "
                    "Assign to variables only. Build new lists/dicts with literals. "
                    "No item/field writes, .append(), .tolist(), array methods, imports or "
                    "comprehensions. Use only listed functions, np.*, np.linalg.* and pyrobot.*. "
                    "Use if/else and for i in range(...). "
                    "Preflight checks the entire program before SDK calls.",
                    "methods": {n: description(n) for n in sorted(self.session.available())},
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
                    "builtins": sorted(sdk_policy.BUILTINS) + ["range", "load_array"],
                    "arrays": "Within a policy use shot.data.depth, cloud.data.xyz and "
                    "cloud.data.rgb as NumPy arrays directly. They have NO .ref. Only the MCP "
                    "reply exports arrays as ref, shape, dtype, nbytes. Use load_array(ref) "
                    "with a ref string from a PREVIOUS policy. JPEGs are previews only.",
                    "motion": "SDK uses native units and constraints (base_link, metres, radians, "
                    "seconds, XYZW quaternions). Check measured feedback before proceeding.",
                },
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
        if self.recorder is not None:
            try:
                self.recorder.record(
                    tool=name,
                    args=args,
                    value=value,
                    frames=frames,
                    elapsed_s=time.monotonic() - started,
                )
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                print(f"pyrobot recorder write failed: {msg}", file=sys.stderr)
                value["logging_error"] = msg
        return value, frames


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
    log_dir: str | Path | None = None,
    on_shutdown: Callable[[], None] | None = None,
) -> None:
    import uvicorn

    class _PyRobotServer(uvicorn.Server):
        def handle_exit(self, sig: int, frame: Any) -> None:
            session.begin_shutdown()
            super().handle_exit(sig, frame)

    app = create_app(session, log_dir=log_dir, on_shutdown=on_shutdown)
    _PyRobotServer(uvicorn.Config(app, host=host, port=port)).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-url", required=True)
    parser.add_argument(
        "--expected-model",
        default=None,
        help="Optional robot_model check on startup and capability refresh",
    )
    parser.add_argument("--port", type=int, default=8223)
    parser.add_argument(
        "--allow-motion",
        action="store_true",
        help="Enable native SDK motion and scan methods authorized by backend supported_apis",
    )
    parser.add_argument("--timeout-s", type=float, default=10.0)
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Optional directory to persist policies, MCP events, RGB PNGs and raw .npy arrays",
    )
    args = parser.parse_args()
    with Robot(args.backend_url, timeout_s=args.timeout_s) as robot:
        session = PyRobotSession(
            robot,
            allow_motion=args.allow_motion,
            expected_model=args.expected_model,
        )
        run_server(
            session,
            host="127.0.0.1",
            port=args.port,
            log_dir=args.log_dir,
            on_shutdown=robot.close,
        )


if __name__ == "__main__":
    try:
        main()
    except SessionError as exc:
        raise SystemExit(f"PyRobot session failed: {exc}") from exc
