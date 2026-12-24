"""G1 video timing and optional encoder checks."""

import asyncio
from contextlib import suppress
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def video(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import pyrobot_g1_video

    return pyrobot_g1_video


@pytest.mark.parametrize(
    ("sim", "expected"),
    [
        ([0, 0, 0], [0, 1, 2]),
        ([4, 4.25, 5], [0, 1, 1, 2, 2]),
        ([4, 4.25, 4.27], [0, 1, 2]),
    ],
)
def test_timing(video, sim, expected):
    rows = [dict(sim=t, motion=i / 4, wall=i * 30, qpos=i) for i, t in enumerate(sim)]
    assert list(video.frames(rows, 4)) == expected


def test_idle_and_final_state(video, tmp_path):
    robot = SimpleNamespace(data=SimpleNamespace(time=0, qpos=np.zeros(1)), active=None)
    path = tmp_path / "states.jsonl"

    async def run():
        task = asyncio.create_task(video.sample(robot, path))
        await asyncio.sleep(0.03)
        robot.data.qpos[0] = 1
        await asyncio.sleep(0.03)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    asyncio.run(run())
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["qpos"] for r in rows] == [[0], [1]]
    assert list(video.frames(rows, 20)) == [[1]]


def test_video_index_and_decoding(video, tmp_path):
    mj = pytest.importorskip("mujoco")
    imageio = pytest.importorskip("imageio.v2")
    pytest.importorskip("imageio_ffmpeg")
    model = mj.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint/><geom size=".1"/></body></worldbody></mujoco>'
    )
    data = mj.MjData(model)

    async def capture(name):
        assert name == "sensor"
        return {"rgb": np.full((16, 16, 3), int(data.qpos[0]), dtype=np.uint8)}

    robot = SimpleNamespace(model=model, data=data, capture_observation=capture)
    states = tmp_path / "states.jsonl"
    states.write_text("".join(json.dumps(dict(sim=i, qpos=[i * 100])) + "\n" for i in range(2)))
    asyncio.run(video.encode(robot, states, tmp_path, ["sensor"], 2))
    assert json.loads((tmp_path / "video-index.json").read_text()) == {
        "fps": 2,
        "frames": {"sensor": 3},
    }
    videos = tmp_path / "videos"
    assert list(videos.iterdir()) == [videos / "sensor.mp4"]
    with imageio.get_reader(videos / "sensor.mp4") as reader:
        values = [frame.mean() for frame in reader]
    assert len(values) == 3
    assert values[-1] - values[0] > 90


def test_overview_ignores_invisible_tracking_body(video):
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string(
        '<mujoco><worldbody><body><geom size=".1"/></body>'
        '<body pos="1 0 0"><geom size=".1"/></body>'
        '<body mocap="true"/></worldbody></mujoco>'
    )
    robot = SimpleNamespace(model=model, data=mj.MjData(model))
    mj.mj_forward(model, robot.data)
    initial = video.overview(robot)
    robot.data.mocap_pos[0] = [2, 3, 4]
    mj.mj_forward(model, robot.data)
    replay = video.overview(robot)
    np.testing.assert_array_equal(initial.lookat, replay.lookat)
    assert initial.distance == replay.distance > 0
