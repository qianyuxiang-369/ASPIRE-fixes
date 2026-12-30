"""Optional tool-only verifier for one PyRobot Fix Loop campaign. Never publishes a skill."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign import (
    SKILL_ROOT,
    campaign_settings,
    skill_library_sha,
    task_dir,
    validate_skill_report,
    verification_dir,
)
from dispatch import VERIFIER_TEMPLATE, lint_staged_proposal, stage_proposals
from pyrobot_worker import Worker, read
from run_validation import write_json_atomic

from cap_harness.pyrobot import fix, guidance
from cap_harness.pyrobot.tasks import assignment, task_spec


def verifier_prompt(task, proposal, config):
    native = VERIFIER_TEMPLATE.read_text()
    rules = native[
        native.index("Another agent already") : native.index(
            "---", native.index("Another agent already")
        )
    ]
    rubric = native[
        native.index("`verdict` is exactly") : native.index(
            "Also write `$VERIFY_DIR/verification.md`"
        )
    ]
    return "\n\n".join(
        (
            rules.strip(),
            assignment(task),
            (SKILL_ROOT / "skills/pyrobot.md").read_text(),
            guidance.experience(SKILL_ROOT, config).partition("\n- At finish")[0],
            "# Unverified proposals\n" + proposal.split("---\n", 1)[1],
            "Use only the simulation tools. No shell, prior solutions, seed identities or private "
            "records. State which proposals you expect to apply. Call observe for the public "
            "observations and API, describe for details. Submit a standalone policy from scratch. "
            "Apply the proposals "
            "as written. Measure the mechanism, not just the score. Use only runtime measurements "
            "and public calibration. Each submit runs all five development cases. If fewer than "
            "four pass, diagnose from your own evidence and submit once more. Stop after two "
            "attempts or the first 4/5. Return the report, including each proposal in order. "
            "Report void if the reading rules were breached. The coordinator checks actual scores.",
            rubric.strip(),
        )
    )


def report_schema():
    def obj(**fields):
        return dict(
            type="object", properties=fields, required=list(fields), additionalProperties=False
        )

    text = dict(type="string")
    strings = dict(type="array", items=text)
    entry = obj(
        title=text,
        disposition=dict(type="string", enum=["sound", "defective", "untested"]),
        note=text,
    )
    return obj(
        verdict=dict(type="string", enum=["verified", "refuted", "void"]),
        skills_applied=strings,
        proposals=dict(type="array", items=entry),
        gaps=strings,
        notes=text,
    )


def verdict(scores, declared):
    if declared == "void" or not scores:
        return "void"
    if max(scores) >= 4:
        return "verified"
    return "refuted" if len(scores) == 2 else "void"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="output root of pyrobot-fix")
    parser.add_argument("--reviewed", help="SHA-256 of the reviewed, public-only prompt")
    parser.add_argument("--model", default="gpt-6.1-terra")
    args = parser.parse_args()
    campaign = args.study.resolve() / "campaign"
    (spec,) = read(campaign / "tasks.json")
    task = task_spec(spec["task_name"], spec["language"])
    key = task["benchmark"], task["suite"], task["task_id"]
    source = task_dir(campaign, *key) / "skill_report.json"
    report = read(source)
    if problems := validate_skill_report(report):
        parser.error("; ".join(problems))
    if (report["benchmark"], report["suite"], report["task_id"]) != key:
        parser.error("Skill report belongs to another task")
    if report["skill_library_sha"] != skill_library_sha():
        parser.error("Restore the skill library used by this campaign")
    folder = verification_dir(campaign, *key)
    config = read(args.study / "experiment.json")
    target = folder / "verification_report.json"
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if target.exists():
        previous = read(target)
        if previous.get("skill_report_sha256") != source_sha or (
            args.reviewed and args.reviewed != previous.get("prompt_sha256")
        ):
            parser.error("Use a separate study for a different source or prompt")
        print(target)
        return
    proposed = folder / "proposed_skills.md"
    count = stage_proposals(campaign, *key, proposed)
    lint_staged_proposal(proposed)
    prompt = verifier_prompt(task, proposed.read_text(), config)
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    if not args.reviewed:
        (folder / "review.md").write_text(prompt)
        print(folder / "review.md", digest)
        return
    if args.reviewed != digest:
        parser.error("Reviewed prompt differs from the current proposals or library")
    seeds = campaign_settings(campaign)["dev_seeds"][:5]
    if len(set(seeds)) != 5:
        parser.error("Five distinct development cases required")
    # An isolated campaign exposes only the verifier's own trials, never the original ledger.
    cfg = dict(
        config, versions=2, verification=digest, model=args.model, practice=True, tool_guide=True
    )
    (folder / "campaign").mkdir(exist_ok=True)
    for path, value in (
        (folder / "experiment.json", cfg),
        (folder / "campaign/tasks.json", [task]),
        (folder / "campaign/campaign.json", dict(dev_seeds=seeds)),
    ):
        if path.exists() and read(path) != value:
            parser.error("Verification input changed on resume")
        if not path.exists():
            write_json_atomic(path, value)
    answer = json.loads(
        fix._codex(
            args.model,
            folder / "verifier",
            prompt,
            tools=fix.tool_settings(folder, cfg),
            schema=report_schema(),
        )
    )
    scores = [s["protocol_passes"] for s in Worker(folder).evaluated().values()]
    if len(answer["proposals"]) != count:
        parser.error("Missing per-proposal dispositions")
    answer.update(
        schema_version=1,
        benchmark=key[0],
        suite=key[1],
        task_id=key[2],
        seeds=seeds,
        attempts_used=len(scores),
        trials=5,
        passes=max(scores, default=0),
        verdict=verdict(scores, answer["verdict"]),
        skill_library_sha=report["skill_library_sha"],
        prompt_sha256=digest,
        skill_report_sha256=source_sha,
    )
    write_json_atomic(target, answer)
    print(target)


if __name__ == "__main__":
    main()
