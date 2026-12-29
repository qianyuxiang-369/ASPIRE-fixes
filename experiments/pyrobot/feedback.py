"""Post-run feedback for the PyRobot simulation Fix Loop. No live robot imports."""

import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(run):
    """Read a finalized native run. Never forward the condition or joint seeds."""

    def read(name):
        return json.loads((run / name).read_text())

    outcome = read("outcome.json")
    if outcome["termination_reason"] == "harness_error" or outcome["finalization_errors"]:
        raise ValueError(f"Incomplete simulation: {run}")
    score = read("evaluation/protocol.json")
    execution = read("pyrobot/execution.json")
    (trace,) = run.glob("trace/calls/*/output.json")
    calls = json.loads(trace.read_text())["calls"]
    failure = next((c for c in calls if not c["ok"]), None)
    error = (failure or {}).get("error") or outcome["error"]
    ik = next((step for step in execution.get("ik", []) if step["error"]), None)
    lifted = bool(score.get("lifts"))
    moved = any(
        c["ok"]
        and c["tool"]
        in {"pyrobot.move_to_pose", "pyrobot.move_by_pose", "pyrobot.move_joint_trajectory"}
        for c in calls
    )
    return dict(
        passed=outcome["task_success"],
        program_ok=outcome["program_ok"],
        collision=score["collision"],
        moved=moved,
        lifted=lifted,
        released_after_lift=lifted and score["released"],
        stable=score.get("stable"),
        peak_grasp_lift_m=max(score.get("peak_lifts_m", {}).values(), default=0),
        failed_call=failure and failure["tool"],
        error=error,
        rejected_ik=ik
        and dict(
            target=ik["target"],
            residual=ik["error"].get("details"),
            tolerance=execution["ik_tolerance"],
        ),
    )


def rank(rows, *, progress=False):
    """Keep task success primary. Break ties using measured progress only if enabled."""
    passed = sum(r["passed"] for r in rows)
    ok = sum(r["program_ok"] for r in rows)
    if not progress:
        return passed, ok
    clear = [r for r in rows if not r["collision"]]
    return (
        passed,
        len(clear),
        sum(r["released_after_lift"] for r in clear),
        sum(r["lifted"] for r in clear),
        sum(r["moved"] for r in clear),
        ok,
    )


def report(runs):
    rows = [summarize(p) for p in runs]
    return dict(
        counts=dict(Counter(key for row in rows for key, value in row.items() if value is True)),
        trials=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    print(json.dumps(report(parser.parse_args().runs), indent=2, ensure_ascii=False))
