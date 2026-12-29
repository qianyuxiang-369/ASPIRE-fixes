import json
from pathlib import Path

import pytest


@pytest.fixture
def feedback(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/pyrobot"))
    import feedback

    return feedback


def test_selection_preserves_success_and_uses_safe_progress(feedback):
    idle = dict(
        passed=False,
        program_ok=True,
        moved=False,
        lifted=False,
        released_after_lift=False,
        collision=False,
    )
    motion = dict(idle, moved=True, program_ok=False)
    lift = dict(motion, lifted=True)
    release = dict(lift, released_after_lift=True, program_ok=True)
    collision = dict(release, collision=True)
    passed = dict(release, passed=True)

    def rank(r):
        return feedback.rank([r], progress=True)

    assert feedback.rank([idle]) > feedback.rank([motion])
    assert rank(passed) > rank(release) > rank(lift) > rank(motion) > rank(idle) > rank(collision)


@pytest.mark.parametrize("motion", ["pyrobot.move_by_pose", "pyrobot.move_joint_trajectory"])
def test_post_run_feedback(feedback, tmp_path, motion):
    def write(path, value):
        p = tmp_path / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value))

    error = dict(code="IK_UNREACHABLE")
    outcome = dict(
        program_ok=False,
        task_success=False,
        termination_reason="program_error",
        error="interrupted",
        finalization_errors=[],
    )
    write("outcome.json", outcome)
    write(
        "trace/calls/one/output.json",
        dict(
            calls=[
                dict(ok=True, tool=motion),
                dict(ok=False, tool="pyrobot.move_to_pose", error=error),
            ]
        ),
    )
    write("evaluation/protocol.json", dict(lifts=[], released=True, collision=False))
    write(
        "pyrobot/execution.json",
        dict(
            condition="hidden",
            ik_tolerance=dict(position_m=0.01),
            ik=[dict(error=dict(details=dict(position_error_m=0.2)), target={}, joints="hidden")],
        ),
    )
    report = feedback.report([tmp_path])
    assert "hidden" not in json.dumps(report)
    row = report["trials"][0]
    assert row["error"] == error and row["rejected_ik"]["residual"]["position_error_m"] == 0.2
    assert row["moved"] and not row["released_after_lift"]
    write("pyrobot/execution.json", {})
    assert feedback.summarize(tmp_path)["rejected_ik"] is None
    write("outcome.json", dict(outcome, termination_reason="harness_error"))
    with pytest.raises(ValueError):
        feedback.summarize(tmp_path)
