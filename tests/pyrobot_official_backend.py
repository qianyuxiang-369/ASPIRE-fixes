"""Serve the vendor's offline pytest fixture over loopback in its own interpreter."""

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock


async def serve(root: Path, model: str, out: Path):
    sys.path[:0] = [
        str(root / name)
        for name in ("tests", "tests/offline", "src", "third_party", "pyrobot_sdk/src")
    ]
    import network_guard

    network_guard.install(out)
    from aiohttp import web
    import pytest
    import test_sdk_backend as official

    configs = {
        "ubt_cruzr_s2": (official.CRUZR_PROFILE, official.CRUZR_URDF),
        "agibot_g1": (official.G1_PROFILE, official.G1_URDF),
    }
    fixture = asynccontextmanager(official.backend.__wrapped__)
    requests = []
    with TemporaryDirectory() as temp, pytest.MonkeyPatch.context() as patch:
        async with fixture(Path(temp), patch, SimpleNamespace(param=configs[model])) as (op, send):
            assert isinstance(op.robot, official.FakeRobot) and op.profile["robot_id"] == model
            # The upstream fixture stubs ordinary IK/FK only. Keep reference IK offline too.
            solver = op.kinematic_solver
            solver.solve_with_reference = AsyncMock(
                return_value={
                    **solver.solve.return_value,
                    "verified_pose": solver.fk.return_value["pose"],
                }
            )

            # The fixture already started and froze its app. Only add a real HTTP listener.
            async def handle(request):
                response = await send.app._handle(request)
                item = dict(method=request.method, path=request.path, status=response.status)
                if request.query:
                    item["query"] = dict(request.query)
                if request.content_type == "application/json" and request.content_length:
                    item["body"] = await request.json()
                requests.append(item)
                return response

            runner = web.ServerRunner(web.Server(handle, request_factory=send.app._make_request))
            await runner.setup()
            try:
                await web.TCPSite(runner, "127.0.0.1", 0).start()
                ready = out / "port.tmp"
                ready.write_text(str(runner.addresses[0][1]))
                ready.rename(out / "port")
                await asyncio.to_thread(sys.stdin.readline)
            finally:
                await runner.cleanup()
                report = dict(
                    model=model,
                    requests=requests,
                    fake_calls=op.robot.calls,
                    session_released=op.sdk_session is None,
                )
                (out / "backend.json").write_text(json.dumps(report, indent=2))
    assert not list(network_guard.violations(out))


if __name__ == "__main__":
    asyncio.run(serve(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])))
