"""Post-run feedback for the PyRobot simulation Fix Loop. No live robot imports."""

import argparse
import ast
from collections import Counter
import hashlib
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
    output = json.loads(trace.read_text())
    calls = output["calls"]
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
    row = dict(
        passed=outcome["task_success"],
        program_ok=outcome["program_ok"],
        protocol_success=outcome["task_success"] and outcome["program_ok"],
        reached_sdk=bool(calls),
        collision=score["collision"],
        self_contact=score.get("self_contact"),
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
            diagnosis=ik.get("diagnosis"),
        ),
    )
    if "events" in score:
        events = score["events"]
        relevant = {event.get("call") for event in events}
        row.update(
            events=events,
            final_errors_m=score.get("errors_m"),
            actions=[
                c
                for c in output.get("activity", [])
                if c["index"] in relevant
                or "error" in c
                or c.get("tool")
                in {
                    "plan_paths",
                    "plan_view",
                    "measure_surface",
                    "plan_scene",
                    "plan_motion",
                    "contact_grasps",
                    "fuse_clouds",
                }
            ],
        )
    return row


def revision(rows, previous=()):
    """Show paired changes on the same ordered development set, never change ranking."""
    failures = {}
    for i, row in enumerate(rows):
        if row["protocol_success"]:
            continue
        if not row["program_ok"]:
            key = row["failed_call"] or "program"
        elif row["collision"] or row.get("self_contact"):
            key = "contact flag"
        else:
            key = "completed, unmet goal"
        failures.setdefault(key, []).append(i)
    result = dict(failures=dict(sorted(failures.items(), key=lambda pair: -len(pair[1]))))
    if previous:
        changes = {}
        for key in (
            "program_ok",
            "protocol_success",
            "lifted",
            "released_after_lift",
            "collision",
            "self_contact",
        ):
            on, off = [], []
            for i, (a, b) in enumerate(zip(previous, rows, strict=True)):
                if bool(a.get(key)) != bool(b.get(key)):
                    (on if b.get(key) else off).append(i)
            if on or off:
                changes[key] = dict(added=on, removed=off)
        result["changes"] = changes
    return result


def rank(rows, *, progress=False):
    """Use the native first two keys. Count milestones per trial, never raw call counts."""
    passed = sum(r["passed"] for r in rows)
    ok = sum(r["program_ok"] for r in rows)
    if not progress:
        return passed, ok
    clear = [r for r in rows if not r["collision"] and not r.get("self_contact")]
    return (
        passed,
        ok,
        sum(r["passed"] and r["program_ok"] for r in rows),
        len(clear),
        sum(r["released_after_lift"] for r in clear),
        sum(r["lifted"] for r in clear),
        sum(r["moved"] for r in clear),
        sum(r["reached_sdk"] for r in clear),
    )


def candidate(source: bytes, rows):
    """Rank one complete development sweep. This record conveys no deployment permission."""
    key = rank(rows, progress=True)
    return dict(
        sha256=hashlib.sha256(source).hexdigest(),
        trials=len(rows),
        rank=[*key, -sum(1 for _ in ast.walk(ast.parse(source)))],
        protocol_passes=key[2],
        contact_flags=len(rows) - key[3],
        milestones=[
            sum(r[k] for r in rows)
            for k in ("released_after_lift", "lifted", "moved", "reached_sdk")
        ],
    )


def select(versions):
    if not versions or len({v["trials"] for v in versions.values()}) != 1:
        raise ValueError("Compare complete versions on the same development set")
    version = max(versions, key=lambda name: (versions[name]["rank"], versions[name]["sha256"]))
    info = versions[version]
    choice = dict(
        version=version,
        status="development_pass" if info["protocol_passes"] else "failure_sample",
        **info,
    )
    if not info["protocol_passes"]:
        # Preserve diagnostic progress even if every advanced attempt collided.
        furthest = max(
            versions,
            key=lambda k: (versions[k]["milestones"], versions[k]["rank"], versions[k]["sha256"]),
        )
        if versions[furthest]["milestones"] > info["milestones"]:
            choice["progress_only"] = furthest
    return choice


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
