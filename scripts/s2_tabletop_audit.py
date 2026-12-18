"""Triage completed S2 regression batches offline, without changing any scores."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


def clock_evidence(samples: list[dict]) -> dict:
    """Count released samples where only the rotary clock check is missing."""
    supported = [
        s
        for s in samples
        if s["reference_ok"] and s["at_rest"] and s["rotary_N"] > 0 and s["jaw_N"] == [0.0, 0.0]
    ]
    outside = [s for s in supported if s["in_window"] is False]
    return {
        "retained": len(samples),
        "supported_at_rest": len(supported),
        "supported_outside_window": len(outside),
        "min_abs_clock_error_deg": min((abs(s["clock_error_deg"]) for s in outside), default=None),
        "max_abs_depth_mm": max((abs(s["depth_mm"]) for s in outside), default=None),
    }


def audit(batch: Path) -> dict:
    """Read summaries from the regression runner. Reject stale or mixed reports."""
    summary = json.loads((batch / "summary.json").read_text())
    combined = "seeds" in summary
    reports = summary.get("seeds", [summary])
    versions = {(r["suite"], r["source_sha256"], r["policy_sha256"]) for r in reports}
    if len(versions) != 1:
        raise ValueError("mixed suite or sources")
    suite, source, policy = versions.pop()
    failures = Counter()
    disagreements = []
    constraints = []
    clocks = []
    seen = set()
    passed = 0
    for report in reports:
        seed = report["seed"]
        root = batch / f"seed{seed}" if combined else batch
        for row in report["cases"]:
            key = (seed, row["case"])
            if key in seen:
                raise ValueError(f"duplicate episode {key}")
            seen.add(key)
            run = root / row["run"]
            evidence = json.loads((run / "evaluation/success_diagnostics.json").read_text())
            for name in (
                "strict_score",
                "rotary",
                "contact_ok",
                "base_ok",
                "right_park_ok",
                "torso_ok",
            ):
                if row[name] != evidence[name]:
                    raise ValueError(f"stale {name} for {key}")
            passed += int(row["strict_score"])
            if row["policy_ok"] != row["strict_score"]:
                disagreements.append(
                    dict(seed=seed, case=key[1], policy_ok=row["policy_ok"], stage=row["stage"])
                )
            broken = [
                k for k in ("contact_ok", "base_ok", "right_park_ok", "torso_ok") if not row[k]
            ]
            if broken:
                constraints.append(
                    dict(
                        seed=seed,
                        case=key[1],
                        failed=broken,
                        peak_N=evidence["max_unintended_station_contact_N"],
                    )
                )
            if row["reference_rotary"] and not row["rotary"]:
                clocks.append(
                    dict(
                        seed=seed, case=key[1], **clock_evidence(evidence.get("rotary_samples", []))
                    )
                )
            if not row["strict_score"]:
                failures[row["stage"] or "completed_without_strict_score"] += 1
    if passed != summary["counts"]["strict_score"] or len(seen) != summary.get(
        "episodes", len(seen)
    ):
        raise ValueError("inconsistent summary totals")
    return dict(
        suite=suite,
        source_sha256=source,
        policy_sha256=policy,
        episodes=len(seen),
        strict_passes=passed,
        failed_by_policy_stage=dict(failures),
        disagreements=disagreements,
        constraint_failures=constraints,
        reference_only_rotary=clocks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    print(json.dumps(audit(parser.parse_args().batch), indent=2))
