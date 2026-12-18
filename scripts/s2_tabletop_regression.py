"""Run a frozen Tabletop S2 policy and harness over fixed-base layouts."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

SUITE = "fixed_robot_v7_success4"
CASES = (0, 1, 3, 8)
SUITES = {SUITE: CASES, "fixed_robot_v7_12": tuple(range(12))}
ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "examples/tabletop_s2/assembly.py"


def snapshot(root: Path) -> dict:
    """Hash the actual public tools, controller, harness, and policy together."""
    files = sorted(
        p
        for p in (root / "src/cap_harness").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
    files.extend(
        [root / "examples/tabletop_s2/assembly.py", root / "scripts/s2_tabletop_regression.py"]
    )
    hashes = {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {"sha256": digest, "files": hashes}


def freeze(batch: Path, policy: Path = POLICY) -> Path:
    frozen = batch / "frozen"
    shutil.copytree(
        ROOT / "src/cap_harness",
        frozen / "src/cap_harness",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for src in (POLICY, Path(__file__).resolve()):
        dest = frozen / src.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(policy if src == POLICY else src, dest)
    (batch / "snapshot.json").write_text(json.dumps(snapshot(frozen), indent=2) + "\n")
    return frozen


def _worker(batch, suite, seed, case):
    from cap_harness.run import run_program

    if snapshot(ROOT) != json.loads((batch / "snapshot.json").read_text()):
        raise ValueError("frozen source changed")
    outcome = run_program(
        benchmark="tabletop_s2",
        suite=suite,
        task_id=case,
        seed=seed,
        program_path=POLICY,
        output_root=batch / f"case{case}",
        capture_videos=False,
        flat_layout=True,
    )
    if not outcome.program_ok:
        print(f"case {case}: {outcome.termination_reason}", file=sys.stderr)


def run_batches(batches: dict[int, Path], suite: str, workers: int, policy: Path = POLICY):
    from cap_harness.tabletop_s2.registry import tabletop_root

    root = next(iter(batches.values()))
    root.mkdir(parents=True, exist_ok=False)
    frozen = freeze(root, policy)
    for batch in list(batches.values())[1:]:
        batch.mkdir(parents=True, exist_ok=False)
        shutil.copytree(frozen, batch / "frozen")
        shutil.copyfile(root / "snapshot.json", batch / "snapshot.json")

    def run(pair):
        seed, case = pair
        batch = batches[seed]
        source = batch / "frozen"
        env = dict(
            os.environ,
            CAP_HARNESS_TABLETOP_S2_ROOT=str(tabletop_root()),
            PYTHONPATH=os.pathsep.join((str(source / "src"), os.environ.get("PYTHONPATH", ""))),
        )
        cmd = [
            sys.executable,
            str(source / "scripts/s2_tabletop_regression.py"),
            str(batch),
            "--suite",
            suite,
            "--seed",
            str(seed),
            "--worker-case",
            str(case),
        ]
        with (batch / f"case{case}.log").open("w") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, [(seed, case) for case in SUITES[suite] for seed in batches]))


def planning_diagnostics(program: dict) -> dict:
    """Keep preview messages separate from the steps spent on actual transfers."""
    lines = program.get("stdout", "").splitlines()
    return {
        "planning_timeout_messages": sum("transit: planning_timeout" in line for line in lines),
        "coupled_retries_after_timeout": sum(
            "locked-lifter planning_timeout, retrying coupled" in line for line in lines
        ),
        "transit_steps": [
            call["outputs_summary"]["steps_executed"]
            for call in program.get("calls", ())
            if call.get("tool") == "tabletop_s2.transit_10dof"
            and "steps_executed" in (call.get("outputs_summary") or {})
        ],
    }


def summarize(batch: Path, seed: int, suite: str = SUITE) -> dict:
    """Reject incomplete or mixed batches. Use only the harness for scoring."""
    rows = []
    programs = set()
    for case in SUITES[suite]:
        paths = list((batch / f"case{case}").glob("*/*/run.json"))
        if len(paths) != 1:
            raise ValueError(f"expected one run for case {case}, found {len(paths)}")
        run = paths[0].parent
        meta = json.loads(paths[0].read_text())
        if (
            meta["benchmark"] != "tabletop_s2"
            or meta["suite"] != suite
            or meta["seed"] != seed
            or meta["task_id"] != case
            or meta["status"] != "finalized"
        ):
            raise ValueError(f"inconsistent run metadata in {run}")
        programs.add(hashlib.sha256((run / "source/program.py").read_bytes()).hexdigest())
        outcome = json.loads((run / "outcome.json").read_text())
        evidence = json.loads((run / "evaluation/success_diagnostics.json").read_text())
        if not evidence["fixed_base"] or outcome["task_success"] != evidence["strict_score"]:
            raise ValueError(f"inconsistent fixed-base evaluation in {run}")
        replicate = evidence.get("replicate")
        if replicate is None and (batch / "snapshot.json").exists():
            raise ValueError(f"missing perturbation metadata in {run}")
        if replicate is not None and (
            replicate.get("model") != "rm2"
            or replicate.get("replicate") != seed
            or replicate.get("sensors") != "realistic"
        ):
            raise ValueError(f"inconsistent perturbation metadata in {run}")
        program = json.loads((run / "source/program-result.json").read_text())
        result = program.get("result")
        if not isinstance(result, dict):
            result = {"stage": "program", "reason": "missing_result_dictionary"}
        error = result.get("reason")
        rows.append(
            dict(
                case=case,
                run=str(run.relative_to(batch)),
                program_ok=outcome["program_ok"],
                steps=outcome.get("steps_executed"),
                termination=outcome.get("termination_reason"),
                policy_ok=outcome["program_ok"] and result.get("ok") is True,
                stage=result.get("stage"),
                reason=error.get("reason") if isinstance(error, dict) else error,
                lift_mm=round(1000 * evidence["pick_lift_m"], 1),
                regrasp_mm=round(1000 * evidence["regrasp_lift_m"], 1),
                reference_rotary=evidence["reference_seats"]["rotary"],
                planning=planning_diagnostics(program),
                rotary_last_sample=(evidence.get("rotary_samples") or [None])[-1],
                **{
                    key: evidence[key]
                    for key in (
                        "pick_lift_ok",
                        "rotary",
                        "regrasp_lift_ok",
                        "spindle",
                        "contact_ok",
                        "base_ok",
                        "torso_ok",
                        "right_park_ok",
                        "max_unintended_station_contact_N",
                        "strict_score",
                    )
                },
            )
        )
    if len(programs) != 1:
        raise ValueError("mixed policy sources in batch")
    digest = None
    if (batch / "snapshot.json").exists():
        frozen = snapshot(batch / "frozen")
        if frozen != json.loads((batch / "snapshot.json").read_text()):
            raise ValueError("frozen source changed")
        if frozen["files"]["examples/tabletop_s2/assembly.py"] not in programs:
            raise ValueError("unexpected policy source")
        digest = frozen["sha256"]
    return dict(
        suite=suite,
        source_sha256=digest,
        policy_ok=sum(bool(r["policy_ok"]) for r in rows),
        disagreement=[r["case"] for r in rows if r["strict_score"] != r["policy_ok"]],
        seed=seed,
        policy_sha256=programs.pop(),
        cases=rows,
        counts={
            k: sum(int(row[k]) for row in rows)
            for k in ("pick_lift_ok", "rotary", "regrasp_lift_ok", "spindle", "strict_score")
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--suite", choices=SUITES, default=SUITE)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--all-seeds", action="store_true")
    parser.add_argument(
        "--policy", type=Path, default=POLICY, help="Freeze a generated Python policy"
    )
    parser.add_argument("--worker-case", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_case is not None:
        _worker(args.batch, args.suite, args.seed, args.worker_case)
        return 0
    if args.workers < 1:
        parser.error("--workers must be positive")
    reports = []
    batches = (
        {i: args.batch / f"seed{i}" for i in range(3)}
        if args.all_seeds
        else {args.seed: args.batch}
    )
    if not args.summarize_only:
        run_batches(batches, args.suite, args.workers, args.policy)
    for seed, batch in batches.items():
        report = summarize(batch, seed, args.suite)
        reports.append(report)
        (batch / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"seed {seed}", report["counts"], flush=True)
    if args.all_seeds:
        if len({(r["policy_sha256"], r["source_sha256"]) for r in reports}) != 1:
            raise ValueError("mixed policy or harness sources across seeds")
        counts = {k: sum(r["counts"][k] for r in reports) for k in reports[0]["counts"]}
        combined = dict(
            counts=counts,
            episodes=sum(len(r["cases"]) for r in reports),
            seeds=reports,
            source_sha256=reports[0]["source_sha256"],
            policy_ok=sum(r["policy_ok"] for r in reports),
            disagreement=[(r["seed"], c) for r in reports for c in r["disagreement"]],
        )
        (args.batch / "summary.json").write_text(json.dumps(combined, indent=2) + "\n")
    return int(
        any(not row["strict_score"] or not row["program_ok"] for r in reports for row in r["cases"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
