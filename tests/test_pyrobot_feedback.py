import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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
        reached_sdk=True,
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
    assert rank(passed) > rank(release) > rank(idle) > rank(lift) > rank(motion)
    assert rank(release) > rank(collision)
    assert rank(motion) > rank(dict(idle, program_ok=False))
    failed = dict(idle, program_ok=False, reached_sdk=False)
    assert rank(dict(idle, program_ok=False)) > rank(failed)
    versions = {
        "bad": feedback.candidate(b"result=0", [failed]),
        "long": feedback.candidate(b"temp=1\nresult=temp", [motion]),
        "short": feedback.candidate(b"result=1", [motion]),
    }
    chosen = feedback.select(versions)
    assert chosen["version"] == "short" and chosen["status"] == "failure_sample"
    assert chosen == feedback.select(dict(reversed(list(versions.items()))))
    diagnostic = feedback.select(
        {
            "stalled": versions["bad"],
            "unsafe": feedback.candidate(b"result=3", [dict(collision, program_ok=False)]),
        }
    )
    assert diagnostic["version"] == "stalled" and diagnostic["progress_only"] == "unsafe"
    assert diagnostic["status"] == "failure_sample"
    versions["crash"] = feedback.candidate(b"result=2", [dict(passed, program_ok=False)])
    assert feedback.select(versions)["status"] == "failure_sample"
    versions["good"] = feedback.candidate(b"result=3", [passed])
    assert feedback.select(versions)["status"] == "development_pass"
    versions["incomplete"] = feedback.candidate(b"result=4", [])
    with pytest.raises(ValueError, match="complete"):
        feedback.select(versions)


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
    assert "events" not in row
    events = [dict(event="contact", call=2, link="wrist")]
    write("evaluation/protocol.json", dict(lifts=[], released=True, collision=False, events=events))
    trace = tmp_path / "trace/calls/one/output.json"
    activity = [dict(index=1), dict(index=2), dict(index=3, error="IK_UNREACHABLE")]
    write("trace/calls/one/output.json", dict(json.loads(trace.read_text()), activity=activity))
    detailed = feedback.summarize(tmp_path)
    assert detailed["events"] == events and detailed["actions"] == activity[1:]
    assert "hidden" not in json.dumps(detailed)
    write("pyrobot/execution.json", {})
    assert feedback.summarize(tmp_path)["rejected_ik"] is None
    write("outcome.json", dict(outcome, termination_reason="harness_error"))
    with pytest.raises(ValueError):
        feedback.summarize(tmp_path)


def test_delayed_support_then_disturbance(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from pyrobot_swap.events import Events

    obj = SimpleNamespace(xpos=np.zeros(3))
    palm = SimpleNamespace(xpos=np.zeros(3), xmat=np.eye(3))
    data = SimpleNamespace(time=0, body=lambda name: obj if name == "item" else palm)
    robot = SimpleNamespace(data=data, active=object())
    events = Events(robot)

    def sample(links, supported=False, opposed=False):
        data.time += 0.002
        events.observe(
            robot,
            "item",
            np.zeros(3),
            tolerance=0.01,
            links=links,
            supported=supported,
            opposed=opposed,
            raised=False,
        )

    sample({"finger", "thumb"}, opposed=True)
    obj.xpos[0] = 0.003
    sample({"finger", "thumb"}, opposed=True)
    sample(set())
    sample(set(), supported=True)
    robot.active = object()
    sample({"wrist"}, supported=True)
    obj.xpos[0] = 0.012
    sample({"wrist"}, supported=True)
    programs = [
        dict(
            seq=2,
            activity=[
                dict(
                    index=9,
                    start_ns=events.items[-2]["wall_ns"],
                    end_ns=events.items[-1]["wall_ns"],
                )
            ],
        )
    ]
    rows = events.report(programs)
    assert rows == events.report(programs) and "wall_ns" not in json.dumps(rows)
    assert next(e for e in rows if e["event"] == "grip_ended")[
        "relative_change_m"
    ] == pytest.approx(0.003)
    assert [e["event"] for e in rows[-3:]] == [
        "released_on_support",
        "contact",
        "left_goal_after_release",
    ]
    assert "call" not in rows[-3] and rows[-2]["link"] == "wrist"
    assert rows[-1]["call"] == 9 and rows[-1]["program"] == 2
    assert rows[-1]["displacement_m"] == pytest.approx(0.009)
    for _ in range(3):
        events.emit(robot, "obstacle", "collision", link="elbow")
    robot.active = object()
    events.emit(robot, "obstacle", "collision", link="elbow")
    assert [e["event"] for e in events.items[len(rows) :]] == ["collision", "collision"]

    # A temporary placement can be disturbed even though it was never at its goal.
    robot.active = object()
    obj.xpos[0] = 0.15
    sample({"thumb", "finger"}, opposed=True)
    sample(set(), supported=True)
    sample({"wrist"}, supported=True)
    obj.xpos[0] += 0.02
    sample(set(), supported=True)
    assert events.items[-1]["event"] == "post_release_drift"
    assert events.items[-1]["displacement_m"] == pytest.approx(0.02)
    assert any(e.get("after_release") and e["link"] == "wrist" for e in events.items)
    robot.active = object()
    sample({"thumb", "finger"}, opposed=True)
    sample(set(), supported=True)
    sample({"thumb", "finger"}, opposed=True)
    obj.xpos[0] += 0.04
    sample({"thumb", "finger"}, opposed=True)
    assert "item" not in events.released
    assert sum(e["event"] == "post_release_drift" for e in events.items) == 1


def test_motion_time_tracks_serial_calls_including_no_contact(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from pyrobot_swap import events

    data = SimpleNamespace(time=0.6)
    robot = SimpleNamespace(active=None, data=data)
    marks = iter([11, 16, 35])
    monkeypatch.setattr(events.time, "monotonic_ns", lambda: next(marks))
    e = events.Events(robot)
    e.record_step(robot)
    for dt in (0.2, 0.3, 0.5):
        robot.active = object()
        for _ in range(2):
            data.time += dt / 2
            e.record_step(robot)
    robot.active = None
    data.time += 1
    e.record_step(robot)
    calls = [dict(start_ns=a, end_ns=b) for a, b in ((1, 3), (10, 20), (21, 23), (30, 40))]
    assert e.intervals(calls) == [[0, 0], [0, 0.5], [0.5, 0.5], [0.5, 1]] and not e.items


def test_paired_revision_evidence_reports_losses_even_on_ties(feedback):
    failure = dict(protocol_success=False, program_ok=True, collision=False)
    success = dict(failure, protocol_success=True, lifted=True)
    fault = dict(failure, program_ok=False, failed_call="pyrobot.move_to_pose")
    before = [success, failure, fault, failure]
    current = [failure, success, dict(failure, collision=True), failure]
    changes = feedback.revision(current, before)
    assert changes["failures"] == {"completed, unmet goal": [0, 3], "contact flag": [2]}
    assert next(iter(changes["failures"])) == "completed, unmet goal"
    assert changes["changes"]["protocol_success"] == dict(added=[1], removed=[0])
    assert changes["changes"]["program_ok"] == dict(added=[2], removed=[])
    assert changes["changes"]["collision"] == dict(added=[2], removed=[])
    zero = feedback.revision([dict(failure, lifted=True)], [fault])
    assert zero["changes"]["lifted"]["added"] == [0]
    assert "protocol_success" not in zero["changes"]
    with pytest.raises(ValueError):
        feedback.revision(current, before[:1])
