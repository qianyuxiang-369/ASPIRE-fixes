"""The client runner should work without any simulator imports."""

import hashlib
import json
from pathlib import Path
import sys

import httpx
import pytest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import pyrobot_experiment

    return pyrobot_experiment


@pytest.fixture
def trial(tmp_path):
    run = tmp_path / "run/session"
    (run / "policies").mkdir(parents=True)
    code = 'result = {"ok": False}\n'
    (run / "policies/0002.py").write_text(code)
    event = dict(
        tool="cap_run_program",
        args={"code": code},
        policy_file="policies/0002.py",
        ok=True,
        calls=[{"tool": "pyrobot.get_state", "ok": True}],
        error=None,
        result={"ok": False, "reason": "out of tolerance", "frame": {"ref": "old_session"}},
    )
    (run / "events.jsonl").write_text(
        '{"tool":"get_capability_graph"}\n' + json.dumps(event) + "\n"
    )
    return tmp_path


def test_prior_receipt_and_evaluation(runner, trial):
    score = {"success": False, "stable": False}
    (trial / "score.json").write_text(json.dumps(score))
    before = runner.feedback(trial)  # legacy P1
    runner.save_execution(trial, {"mode": "agent"}, score)
    assert runner.feedback(trial) == before
    assert "old_session" not in before
    receipt = json.loads(before.rsplit("上一轮结果 ", 1)[1])
    assert receipt["mcp_ok"] and receipt["calls"][0]["ok"]
    assert receipt["policy"] == {"ok": False, "reason": "out of tolerance"}
    assert receipt["evaluation"] == score
    info = json.loads((trial / "execution.json").read_text())
    assert not info["task_success"] and info["programs"][0]["mcp_ok"]


def test_incomplete_and_segmented_runs(runner, trial):
    with pytest.raises(ValueError, match="completed episode"):
        runner.feedback(trial)
    events = trial / "run/session/events.jsonl"
    events.write_text(events.read_text() * 2)
    runner.save_execution(trial, {"mode": "agent"})
    with pytest.raises(ValueError, match="one complete policy"):
        runner.feedback(trial)
    events.unlink()
    with pytest.raises(SystemExit):
        runner.save_execution(trial, {"mode": "agent", "agent_exit": 1})
    assert json.loads((trial / "execution.json").read_text())["programs"] == []


def test_empty_task_cannot_launch_default_or_prior_task(runner, trial, monkeypatch):
    prompt = trial / "empty.txt"
    prompt.write_text("   \n")
    out = trial / "new"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "experiment",
            "--backend-url",
            "http://localhost",
            "--prompt",
            str(prompt),
            "--previous",
            str(trial),
            "--out",
            str(out),
        ],
    )
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2 and not out.exists()


def test_boolean_policy_result_is_independent_of_mcp_success(runner, trial):
    events = trial / "run/session/events.jsonl"
    event = json.loads(events.read_text().splitlines()[-1])
    event["result"] = False
    events.write_text(json.dumps(event) + "\n")
    runner.save_execution(trial, {"mode": "agent"})
    receipt = json.loads(runner.feedback(trial).rsplit("上一轮结果 ", 1)[1])
    assert receipt["mcp_ok"] and receipt["policy"] is False


def test_frozen_bytes_and_unscored_feedback(runner, trial):
    policy = trial / "run/session/policies/0002.py"

    def respond(request):
        call = json.loads(request.content)["params"]
        assert call == {"name": "cap_run_program", "arguments": {"code": policy.read_text()}}
        return httpx.Response(200, json={"result": {"isError": False}})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        info = runner.replay(client, "http://localhost", policy, trial)
    runner.save_execution(trial, info)
    assert (trial / "policy.py").read_bytes() == policy.read_bytes()
    digest = hashlib.sha256(policy.read_bytes()).hexdigest()
    assert info["sha256"] == info["programs"][0]["sha256"] == digest
    assert info["program_ok"] and "task_success" not in info
    assert "out of tolerance" in runner.feedback(trial)
