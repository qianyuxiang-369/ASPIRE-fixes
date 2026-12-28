"""Runner invariants. No model or live robot required."""

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.syspath_prepend(str(ROOT / "experiments/pyrobot"))
    import study

    return study


def test_failed_task_resumes_but_partial_output_does_not(study, tmp_path):
    out = tmp_path / "trial"
    row = dict(task="lift", policy="candidate.py")
    code = b"result = False"
    digest = hashlib.sha256(code).hexdigest()
    (tmp_path / "candidate.py").write_bytes(code)
    session = out / "run/01"
    session.mkdir(parents=True)
    (session / "one.py").write_bytes(code)
    info = dict(
        g1_mujoco=True,
        programs=[dict(file="one.py", sha256=digest)],
        task_success=False,
        sha256=digest,
    )
    (out / "execution.json").write_text(json.dumps(info))
    (out / "score.json").write_text(json.dumps(dict(task="lift", success=False)))
    (out / "video-index.json").write_text('{"frames":{"overview":15}}')
    (out / "videos").mkdir()
    video = out / "videos/overview.mp4"
    video.touch()
    assert not study.complete(out, row)
    video.write_bytes(b"video")
    assert study.complete(out, row)
    with pytest.raises(ValueError, match="Changed inputs"):
        study.complete(out, dict(row, variant="arm"))
    (session / "one.py").write_bytes(b"edited")
    assert not study.complete(out, row)
    (out / "execution.json").write_text("{")
    assert not study.complete(out, row)


def test_feedback_excludes_syntax_rejections(study, tmp_path):
    session = tmp_path / "run/01"
    session.mkdir(parents=True)

    def event(text, calls):
        return json.dumps(
            dict(
                tool="cap_run_program",
                args=dict(code=text),
                calls=calls,
                backend_error=None,
                error=None,
            )
        )

    (session / "events.jsonl").write_text(
        event("before", []) + "\n" + event("accepted", [{"ok": False}])
    )
    (tmp_path / "score.json").write_text('{"success":false}')
    text = study.previous_result(tmp_path)
    assert "accepted" in text and "before" not in text and "false" in text


def test_scheduler_respects_parent_and_skips_complete(study, monkeypatch, tmp_path):
    table = tmp_path / "plan.csv"
    table.write_text("run_id,previous\nthird,second\nfirst,\nsecond,first\n")
    monkeypatch.setattr(study, "complete", lambda path, row: path.name == "first")
    seen = []

    def execute(root, row, port):
        seen.append(row["run_id"])
        return seen[-1]

    monkeypatch.setattr(study, "run_row", execute)
    study.run(table, 12345, 2)
    assert seen == ["second", "third"]
    table.write_text("run_id,previous\na,b\nb,a\n")
    with pytest.raises(ValueError, match="cyclic"):
        study.run(table, 12345, 2)


def test_location_requires_both_centers_and_camera(study):
    pytest.importorskip("mujoco")
    pytest.importorskip("pyrobot_backend")
    from pyrobot_swap.scenes import Scene, localization

    robot = Scene("object")
    result = {
        n: (robot.data.body(n).xpos - robot.data.body("base_link").xpos).tolist()
        for n in ("red", "black")
    }
    event = dict(calls=[], result=result)
    assert not localization(robot, [event])["success"]
    event["calls"] = [dict(tool="pyrobot.capture", ok=True)]
    assert localization(robot, [event])["success"]
    result["red"][0] += 0.011
    assert not localization(robot, [event])["success"]
    result["red"] = None
    assert localization(robot, [event])["errors_m"]["red"] is None


def test_timeout_preserves_single_attempt_for_feedback(study, tmp_path):
    session = tmp_path / "run/01"
    session.mkdir(parents=True)
    event = dict(
        tool="cap_run_program",
        args=dict(code="result = False"),
        calls=[dict(ok=False)],
        backend_error=None,
        error=None,
    )
    (session / "events.jsonl").write_text(json.dumps(event))
    (tmp_path / "execution.json").write_text('{"timeout":true,"agent_exit":124}')
    (tmp_path / "score.json").write_text('{"success":false}')
    assert "result = False" in study.previous_result(tmp_path)


def test_study_uses_shared_simulator_with_strict_scoring(study, tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(study.subprocess, "run", lambda cmd, **kwargs: commands.append(cmd))
    monkeypatch.setattr(study, "complete", lambda *_: True)
    study.run_row(tmp_path, dict(run_id="trial", task="lift", policy="candidate.py"), 19125)
    (cmd,) = commands
    assert Path(cmd[1]) == ROOT / "scripts/pyrobot_g1_swap.py"
    assert "--video" in cmd and "--strict-score" in cmd
