"""Regression reports must not count script completion or a reference-only seat."""

import json
from pathlib import Path
import runpy

import pytest


def test_four_layout_summary_and_batch_integrity(tmp_path):
    runner = runpy.run_path(str(Path("scripts/s2_tabletop_regression.py")))
    for case in (0, 1, 3, 8):
        root = tmp_path / f"case{case}" / f"{case:04}" / "run-1"
        (root / "source").mkdir(parents=True)
        (root / "evaluation").mkdir()
        (root / "run.json").write_text(
            json.dumps(
                dict(
                    benchmark="tabletop_s2",
                    suite="fixed_robot_v7_success4",
                    seed=0,
                    task_id=case,
                    status="finalized",
                )
            )
        )
        (root / "source/program.py").write_text("result = {}")
        (root / "source/program-result.json").write_text(
            json.dumps(
                dict(
                    result=dict(ok=False, stage="rotary_contact", reason=dict(reason="force_limit"))
                )
            )
        )
        (root / "outcome.json").write_text(json.dumps(dict(program_ok=True, task_success=False)))
        (root / "evaluation/success_diagnostics.json").write_text(
            json.dumps(
                dict(
                    fixed_base=True,
                    strict_score=False,
                    reference_seats=dict(rotary=True),
                    pick_lift_ok=True,
                    pick_lift_m=0.115,
                    rotary=False,
                    regrasp_lift_m=0,
                    regrasp_lift_ok=False,
                    spindle=False,
                    contact_ok=True,
                    base_ok=True,
                    torso_ok=True,
                    right_park_ok=True,
                    max_unintended_station_contact_N=0.0,
                )
            )
        )
    summary = runner["summarize"](tmp_path, 0)
    assert summary["counts"] == dict(
        pick_lift_ok=4, rotary=0, regrasp_lift_ok=0, spindle=0, strict_score=0
    )
    assert (
        summary["cases"][0]["reference_rotary"] and summary["cases"][0]["reason"] == "force_limit"
    )
    audit = runpy.run_path("scripts/s2_tabletop_audit.py")["audit"]
    report = tmp_path / "summary.json"
    report.write_text(json.dumps(summary))
    analysis = audit(tmp_path)
    assert analysis["failed_by_policy_stage"] == {"rotary_contact": 4}
    assert len(analysis["reference_only_rotary"]) == 4
    assert not analysis["constraint_failures"]
    summary["cases"][0]["contact_ok"] = False
    report.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="stale contact_ok"):
        audit(tmp_path)
    with pytest.raises(ValueError, match="metadata"):
        runner["summarize"](tmp_path, 1)
    (root / "source/program.py").write_text("result = False")
    with pytest.raises(ValueError, match="mixed"):
        runner["summarize"](tmp_path, 0)
    (root / "run.json").unlink()
    with pytest.raises(ValueError, match="expected one"):
        runner["summarize"](tmp_path, 0)


def test_snapshot_fingerprints_tools_and_controller(tmp_path):
    runner = runpy.run_path(str(Path("scripts/s2_tabletop_regression.py")))
    assert runner["SUITES"]["fixed_robot_v7_12"] == tuple(range(12))
    files = (
        "examples/tabletop_s2/assembly.py",
        "src/cap_harness/api.py",
        "src/cap_harness/tabletop_s2/force_assembly.py",
        "scripts/s2_tabletop_regression.py",
    )
    for path in files:
        source = tmp_path / path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("v1")
    manifest = runner["snapshot"](tmp_path)
    for path in files:
        (tmp_path / path).write_text("v2")
        assert runner["snapshot"](tmp_path)["sha256"] != manifest["sha256"]
        (tmp_path / path).write_text("v1")


def test_agent_program_is_frozen_without_execution(tmp_path):
    import hashlib

    from cap_harness.tabletop_s2.policy_agent import generate_policy

    runner = runpy.run_path("scripts/s2_tabletop_regression.py")
    source = "raise RuntimeError('only the harness may run this')\n"
    program = generate_policy(lambda _: source, tmp_path / "agent")
    prompt = program.with_name("prompt.txt").read_text()
    for name in (
        "estimate_casting_pose",
        "plan_desk_turn",
        "verify_seating",
        "force_guided_spindle_insert",
        "force_guided_rotary_seat",
    ):
        assert f"tabletop_s2.{name}(" in prompt
    assert "success_diagnostics" not in prompt
    digest = hashlib.sha256(source.encode()).hexdigest()
    assert json.loads(program.with_name("generation.json").read_text())["policy_sha256"] == digest
    frozen = runner["freeze"](tmp_path / "batch", program)
    program.write_text("result = True")
    assert runner["snapshot"](frozen)["files"]["examples/tabletop_s2/assembly.py"] == digest
    with pytest.raises(ValueError):
        generate_policy(lambda _: "", tmp_path / "empty")


def test_agent_evaluation_uses_standard_simulation_harness(tmp_path, monkeypatch):
    from cap_harness import run
    from cap_harness.tabletop_s2.policy_agent import evaluate_generated_policy

    monkeypatch.setattr(run, "run_program", lambda **kwargs: kwargs)
    source = 'result = {"ok": False}'
    call = evaluate_generated_policy(lambda _: source, tmp_path / "generated", task_id=8, seed=1)
    assert call["benchmark"] == "tabletop_s2" and call["suite"] == "fixed_robot_v7_12"
    assert (call["task_id"], call["seed"]) == (8, 1)
    assert not call.get("allow_motion")
    assert call["program_path"].read_text() == source
    assert json.loads(call["model_trace"].read_text())["response"] == source


def test_planning_report_distinguishes_preview_messages_from_executed_steps():
    runner = runpy.run_path("scripts/s2_tabletop_regression.py")
    evidence = runner["planning_diagnostics"](
        {
            "stdout": "transit: planning_timeout (1239 checks)\n"
            "transit: locked-lifter planning_timeout, retrying coupled 10-DoF\n",
            "calls": [
                {"tool": "tabletop_s2.transit_10dof", "outputs_summary": {"steps_executed": 34}},
                {"tool": "tabletop_s2.move_line_10dof", "outputs_summary": {"steps_executed": 10}},
                {"tool": "tabletop_s2.transit_10dof", "outputs_summary": None},
            ],
        }
    )
    assert evidence == {
        "planning_timeout_messages": 1,
        "coupled_retries_after_timeout": 1,
        "transit_steps": [34],
    }


def test_clock_audit_only_counts_supported_released_stationary_samples():
    audit = runpy.run_path("scripts/s2_tabletop_audit.py")
    sample = dict(
        reference_ok=True,
        at_rest=True,
        rotary_N=5.4,
        jaw_N=[0.0, 0.0],
        in_window=False,
        clock_error_deg=-0.978,
        depth_mm=-0.01,
    )
    rows = [
        sample,
        dict(sample, at_rest=False),
        dict(sample, rotary_N=0.0),
        dict(sample, jaw_N=[0.0, 0.1]),
        dict(sample, reference_ok=False),
        dict(sample, in_window=True, clock_error_deg=0.0),
    ]
    assert audit["clock_evidence"](rows) == {
        "retained": 6,
        "supported_at_rest": 2,
        "supported_outside_window": 1,
        "min_abs_clock_error_deg": 0.978,
        "max_abs_depth_mm": 0.01,
    }
    assert audit["clock_evidence"]([])["min_abs_clock_error_deg"] is None
