"""PyRobot's native experiment entry points without the optional simulator."""

import json

import pytest

from cap_harness.batch import _task_horizon
from cap_harness.cli import parse_args
from cap_harness.pyrobot import benchmark
from cap_harness.run import run_program


@pytest.mark.parametrize(
    "source, error",
    [
        ("if False:\n    result = 1", "assign result"),
        ("result = pyrobot.move_to_pose()", "missing"),
        ("result = load_array('stale')", "previous session"),
        ("result = np.load('file')", "unavailable"),
        ("result = segment_text(None, 'item')", "unavailable function"),
        ("result = [", "never closed"),
    ],
)
def test_batch_preflight_precedes_all_workers_and_output(tmp_path, monkeypatch, source, error):
    pytest.importorskip("pyrobot_sdk")
    from cap_harness.batch import run_seeds

    monkeypatch.delenv("ASPIRE_PYROBOT_VISION", raising=False)
    program = tmp_path / "program.py"
    program.write_text(source)
    output, sweep = tmp_path / "runs", tmp_path / "scores.jsonl"
    sweep.write_text("keep")
    with pytest.raises((SyntaxError, TypeError, ValueError), match=error):
        run_seeds(
            benchmark="pyrobot-sim",
            suite="g1_swap",
            task_id=2,
            seeds=[51, 52],
            program_path=program,
            output_root=output,
            results_jsonl=sweep,
        )
    assert not output.exists() and sweep.read_text() == "keep"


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
        if ok:
            event["activity"] = [dict(index=1, tool="pyrobot.capture", start_ns=10, end_ns=20)]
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
        if ok:
            info["events"] = [dict(event="contact", call=1)]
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
    evidence = json.loads((root / "evaluation/protocol.json").read_text())
    trace = json.loads(next(root.glob("trace/calls/*/output.json")).read_text())
    if ok:
        assert evidence["events"] == [dict(event="contact", call=1)]
        assert trace["activity"] == [dict(index=1, tool="pyrobot.capture")]
    else:
        assert "events" not in evidence and "activity" not in trace
    assert "condition" not in evidence and "condition" not in trace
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
