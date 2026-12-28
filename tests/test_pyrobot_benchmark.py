"""PyRobot's native experiment entry points without the optional simulator."""

import json

import pytest

from cap_harness.batch import _task_horizon
from cap_harness.cli import parse_args
from cap_harness.pyrobot import benchmark
from cap_harness.run import run_program


@pytest.mark.parametrize("command", ["run", "run-batch"])
def test_simulation_defaults(command):
    args = parse_args(
        [
            command,
            "--benchmark",
            "pyrobot-sim",
            "--suite",
            "g1_swap",
            "--task-id",
            "2",
            "--program",
            "test.py",
            "--seeds" if command == "run-batch" else "--seed",
            "0",
        ]
    )
    assert (args.camera_width, args.camera_height) == (1280, 800)
    assert _task_horizon(args.benchmark, args.suite, args.task_id) == benchmark.HORIZON


@pytest.fixture
def replay(tmp_path, monkeypatch):
    program = tmp_path / "policy.py"
    program.write_text("result = True\n")
    monkeypatch.setattr(benchmark.RunRecorder, "_git", lambda self: {})
    monkeypatch.setattr(benchmark, "simulation_fingerprint", lambda: "test-simulation")

    def run(**options):
        args = dict(
            benchmark="pyrobot-sim",
            suite="g1_swap",
            task_id=2,
            seed=0,
            program_path=program,
            output_root=tmp_path,
            flat_layout=True,
        )
        return run_program(**(args | options))

    return run


@pytest.mark.parametrize(
    "options",
    [
        {"suite": "unknown"},
        {"task_id": -1},
        {"task_id": 4},
        {"camera_width": 800},
        {"seed": -1},
    ],
)
def test_invalid_condition_fails_before_launch(replay, options):
    with pytest.raises(ValueError):
        replay(**options)


@pytest.mark.parametrize(
    ("ok", "truncated", "reason"),
    [
        (True, False, "program_completed"),
        (False, False, "program_error"),
        (False, True, "step_limit"),
    ],
)
def test_native_record_keeps_execution_and_score_separate(
    replay, monkeypatch, ok, truncated, reason
):
    def simulate(recorder, seed, task):
        assert task == "transfer" and seed == 0 and not recorder.capture_videos
        out = recorder.root / "pyrobot"
        run = out / "run/session"
        run.mkdir(parents=True)
        (run / "session.json").write_text('{"capabilities":{"sdk_version":"test"}}')
        event = dict(tool="cap_run_program", calls=[], result=True, error=None)
        (run / "events.jsonl").write_text(json.dumps(event))
        info = dict(
            program_ok=ok,
            condition={"seed": seed},
            camera={},
            solver={},
            trajectory_hz=50,
            timestep=0.002,
            motion_steps=10,
            truncated=truncated,
        )
        (out / "execution.json").write_text(json.dumps(info))
        (out / "score.json").write_text('{"success":false}')
        (out / "states.jsonl").write_text('{"sim":0.6,"qpos":[]}\n')
        return out

    monkeypatch.setattr(benchmark, "_simulate", simulate)
    result = replay(capture_videos=False, max_steps=10)
    assert result.program_ok == ok and result.task_success is False
    root = result.run_dir
    assert root.parent.name == "0000"
    outcome = json.loads((root / "outcome.json").read_text())
    assert outcome["termination_reason"] == reason
    assert outcome["simulator_duration_s"] == 0.02
    assert outcome["environment_truncated"] == truncated
    assert json.loads((root / "source/program-result.json").read_text()) is True
    assert json.loads((root / "run.json").read_text())["simulation"]["condition"] == {"seed": 0}
    assert (root / "episode/steps.jsonl").read_text()
    assert (root / "manifest.json").exists()
    assert not list(root.rglob("*.mp4"))


def test_g1_task_contracts():
    from cap_harness.pyrobot.tasks import task_spec

    assert benchmark.TASKS == ("locate", "lift", "transfer", "swap")
    for index, name in enumerate(benchmark.TASKS):
        spec = task_spec(name)
        assert spec["task_id"] == index and spec["suite"] == "g1_swap"
        assert spec["language"] and spec["task_name"] == name
    with pytest.raises(ValueError):
        task_spec("unknown")
