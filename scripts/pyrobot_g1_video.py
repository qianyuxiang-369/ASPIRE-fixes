"""Optional G1 simulator sidecar. No SDK session or Agent tools."""

import argparse
import asyncio
from contextlib import ExitStack, suppress
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np


def make_app(directory):
    from scripts.g1_mujoco import FOLDER, application

    snapshot = json.loads((FOLDER / "mujoco-ready.json").read_text())
    return application(snapshot, Path(directory))


async def sample(robot, path):
    # Read on the simulator's own event loop, without a second render context.
    d = robot.data
    previous = None
    start = last = time.monotonic()
    elapsed = 0.0
    active = False
    with path.open("x", buffering=1) as stream:
        while True:
            now = time.monotonic()
            moving = robot.active is not None
            if active or moving:
                elapsed += now - last
            last, active = now, moving
            state = (d.time, d.qpos.tobytes())
            if moving or state != previous:
                previous = state
                row = dict(wall=now - start, motion=elapsed, sim=d.time, qpos=d.qpos.tolist())
                print(json.dumps(row), file=stream)
            await asyncio.sleep(0.01)


def frames(rows, fps):
    # mj_forward alone does not advance data.time. Skip idle Agent waits.
    key = "sim" if rows[-1]["sim"] > rows[0]["sim"] else "motion"
    times = np.array([r[key] for r in rows], dtype=float)
    times -= times[0]
    for i in range(int(np.ceil(times[-1] * fps)) + 1):
        t = min(i / fps, times[-1])
        j = int(np.searchsorted(times, t, side="left"))
        if t == times[-1]:
            j = len(rows) - 1
        elif j and t - times[j - 1] < times[j] - t:
            j -= 1
        yield rows[j]["qpos"]


def overview(robot):
    import mujoco as mj

    # Fit the robot and movable bodies without assuming a tabletop layout.
    positions = robot.data.xpos[1:][robot.model.body_geomnum[1:] > 0]
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = (positions.min(0) + positions.max(0)) / 2
    cam.distance = np.linalg.norm(np.ptp(positions, axis=0)) * 1.45
    cam.azimuth, cam.elevation = 135, -22
    return cam


async def encode(robot, states, directory, names, fps):
    import imageio.v2 as imageio
    import mujoco as mj

    with states.open() as stream:
        rows = [json.loads(line) for line in stream]
    videos = directory / "videos"
    videos.mkdir(parents=True)
    # Same H.264, partial-file and frame-index conventions as ASPIRE RunRecorder.
    with ExitStack() as stack:
        if "overview" in names:
            renderer = stack.enter_context(mj.Renderer(robot.model, height=720, width=1280))
        writers = {
            name: stack.enter_context(
                imageio.get_writer(
                    videos / f".{name}.partial.mp4", fps=fps, codec="libx264", macro_block_size=None
                )
            )
            for name in names
        }
        for count, q in enumerate(frames(rows, fps), 1):
            robot.data.qpos[:] = q
            mj.mj_forward(robot.model, robot.data)
            for name, writer in writers.items():
                if name == "overview":
                    # Both live shutdown and offline replay frame the first recorded pose.
                    if count == 1:
                        cam = overview(robot)
                    renderer.update_scene(robot.data, camera=cam)
                    rgb = renderer.render()
                else:
                    rgb = (await robot.capture_observation(name))["rgb"]
                writer.append_data(rgb)
    for name in names:
        (videos / f".{name}.partial.mp4").replace(videos / f"{name}.mp4")
    index = dict(fps=fps, frames=dict.fromkeys(names, count))
    (directory / "video-index.json").write_text(json.dumps(index, indent=2) + "\n")


def main():
    from aiohttp import web
    import mujoco as mj
    from scripts.g1_mujoco import OPERATIONS_KEY

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--video-dir", type=Path, help="Parent directory for a fresh run")
    mode.add_argument("--render", type=Path, help="Rebuild videos from a captured run")
    parser.add_argument("--cameras", nargs="+", default=["overview"])
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--port", type=int, default=18094)
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("fps must be positive")
    os.environ["PYROBOT_DIAGNOSTICS_ENABLED"] = "1"
    if args.render:
        media = args.render / "media"
        meta = json.loads((media / "simulation.json").read_text())
        if meta["backend"] != os.environ["G1_REVISION"]:
            parser.error("Backend revision mismatch")
        os.environ["G1_SCENE"] = meta["scene"]
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        robot = app[OPERATIONS_KEY].robot
        choices = ["overview", *robot.calibration]
        names = choices if args.cameras == ["all"] else list(dict.fromkeys(args.cameras))
        if not set(names) <= set(choices):
            parser.error(f"Choose from {choices} or all")
        if args.video_dir:
            args.video_dir.mkdir(parents=True, exist_ok=True)
            media = Path(tempfile.mkdtemp(prefix="run-", dir=args.video_dir)) / "media"
            media.mkdir()
            meta = dict(
                scene=os.environ["G1_SCENE"],
                backend=os.environ["G1_REVISION"],
                mujoco=mj.__version__,
            )
            (media / "simulation.json").write_text(json.dumps(meta, indent=2))
            print(f"Video run: {media.parent}", flush=True)

            async def record(app):
                task = asyncio.create_task(sample(robot, media / "states.jsonl"))
                try:
                    yield
                finally:
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task

            app.cleanup_ctx.append(record)
            web.run_app(app, host="127.0.0.1", port=args.port)
        output = media
        if args.render:
            output = Path(tempfile.mkdtemp(prefix="render-", dir=args.render)) / "media"
        print(f"Video output: {output}", flush=True)
        began = time.monotonic()

        async def render():
            try:
                await encode(robot, media / "states.jsonl", output, names, args.fps)
            finally:
                await robot.close()

        asyncio.run(render())
        print(f"Video rendering: {time.monotonic() - began:.3f}s", flush=True)


if __name__ == "__main__":
    main()
