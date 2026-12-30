"""The native Fix Loop worker's simulation-only tools. Never hand the author a file path."""

import ast
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from campaign import (
    ROOT,
    SKILL_ROOT,
    campaign_settings,
    heldout_seeds,
    skill_library_sha,
    task_dir,
    validate_skill_report,
)
from run_validation import benchmark_environment, build_identity, sha256_file, write_json_atomic

sys.path.insert(0, str(SKILL_ROOT.parent / "evosearch/scripts"))
sys.path.insert(0, str(ROOT / "experiments/pyrobot"))
from evosearch_eval import existing_outcome
from feedback import candidate, report, revision, select

from cap_harness.environments import camera_size
from cap_harness.pyrobot import guidance
from cap_harness.pyrobot.benchmark import HORIZON, _repos
from cap_harness.pyrobot.extensions import SWITCHES, features
from cap_harness.pyrobot.native import MOTIONS, MUJOCO_EXTENSIONS
from cap_harness.pyrobot.sdk_policy import LOADERS, MAX_CODE, validate_standalone
from cap_harness.pyrobot.server import PyRobotBridge, policy_contract
from cap_harness.pyrobot.tasks import task_spec

MAX_PROBES = 3
MAX_PATH_CHECKS = 8


def read(path):
    return json.loads(path.read_text())


def _reply(data, field=""):
    """Keep long tool replies short enough to review, without pruning evidence."""
    if field:
        if field not in data:
            raise ValueError(f"Available fields: {', '.join(data)}")
        data = {field: data[field]}
    return json.dumps(data, separators=(",", ":"))


def mode_key(name):
    return " ".join(re.findall(r"[^\W_]+", name.casefold()))


def disturbance(events):
    """First displacement after release and any intervening contact, not a causal claim."""
    touched = {}
    for event in events:
        name = event.get("object")
        if event["event"] == "released_on_support":
            touched.pop(name, None)
        elif event["event"] == "contact" and event.get("after_release"):
            touched[name] = {"call": event.get("call"), "link": event["link"]}
        elif event["event"] in ("left_goal_after_release", "post_release_drift"):
            return dict(
                object=name,
                call=event.get("call"),
                last_contact=touched.get(name),
                displacement_m=event["displacement_m"],
            )
    return None


class Worker:
    def __init__(self, out):
        self.config = read(out / "experiment.json")
        campaign = out / "campaign"
        self.settings = campaign_settings(campaign)
        (self.spec,) = read(campaign / "tasks.json")
        self.task = task_dir(campaign, "pyrobot-sim", self.spec["suite"], self.spec["task_id"])
        self.code = self.task / "code"
        self.code.mkdir(exist_ok=True, parents=True)
        self.debug = self.task / "debug"
        self.ledger = self.task / "development.json"
        self.history = read(self.ledger) if self.ledger.exists() else {}
        self.dev = self.settings["dev_seeds"]
        self.env = benchmark_environment("pyrobot-sim", self.config["gpu"], root=ROOT)
        for key in (*SWITCHES, "feedback", "trajectory"):
            self.env["ASPIRE_PYROBOT_" + key.upper()] = str(int(self.config.get(key, False)))
        self.methods = set()
        self.initial = None

    def sweep(self, program, dest, seeds, *, read_only=False):
        """Reuse EvoSearch's exact program/scene identity, including video, on restart."""
        width, height = camera_size("pyrobot-sim", None, None)
        suite, tid = self.spec["suite"], self.spec["task_id"]
        identity = build_identity(
            benchmark="pyrobot-sim",
            suite=suite,
            task_id=tid,
            program=program,
            seeds=seeds,
            init_mode="saved",
            max_steps=HORIZON,
            camera_width=width,
            camera_height=height,
        )
        if identity["simulation_sha256"] != self.config["simulation"]:
            raise RuntimeError("Simulation fingerprint changed")

        def lookup(seed):
            return existing_outcome(dest, "pyrobot-sim", suite, seed, identity)

        dest.mkdir(parents=True, exist_ok=True)
        with (dest / "sweep.log").open("a") as log:
            # The batch inherits stdout, keeping this sweep locked if its caller disappears.
            fcntl.flock(log, fcntl.LOCK_EX)
            records = [lookup(s) for s in seeds]
            missing = [s for s, rec in zip(seeds, records) if not rec]
            if missing and read_only:
                raise ValueError("No matching completed recording")
            if missing:
                cmd = [
                    ROOT / ".venv-pyrobot/bin/cap-harness",
                    "run-batch",
                    "--benchmark",
                    "pyrobot-sim",
                    "--suite",
                    suite,
                    "--task-id",
                    str(tid),
                    "--init-mode",
                    "saved",
                    "--program",
                    program,
                    "--output-root",
                    dest,
                    "--workers",
                    str(min(self.config["workers"], len(missing))),
                    "--recycle-after",
                    "0",
                    "--seeds",
                    *map(str, missing),
                ]
                subprocess.run(
                    cmd,
                    cwd=ROOT,
                    env=os.environ | self.env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
                records = [lookup(s) for s in seeds]
        if not all(records):
            raise RuntimeError("Incomplete sweep. Resume with the same campaign.")
        return [Path(r["_run_dir"]) for r in records]

    def version_dir(self, version):
        return self.debug / ("initial" if version == "v00" else "attempts/" + version)

    def program(self, version):
        return self.code / f"{version}_policy.py"

    def evaluated(self):
        return {k: v["score"] for k, v in self.history.items() if "score" in v}

    def progress(self):
        leading = select(self.evaluated())
        return dict(
            selected=leading["version"],
            progress_only=leading.get("progress_only"),
            remaining=self.config["versions"] - len(self.history),
        )

    def public_counts(self, item):
        counts = item["counts"]
        if self.config["feedback"]:
            return counts
        return {k: counts.get(k, 0) for k in ("passed", "program_ok", "protocol_success")}

    def evaluate(self, version):
        item = self.history[version]
        source = self.program(version)
        if sha256_file(source) != item["sha256"]:
            raise ValueError("Previously submitted source changed")
        dest = self.version_dir(version)
        runs = self.sweep(source, dest, self.dev)
        summary = report(runs)
        write_json_atomic(dest / "feedback.json", summary)
        item["score"] = candidate(source.read_bytes(), summary["trials"])
        item["counts"] = summary["counts"]
        write_json_atomic(self.ledger, self.history)
        responses = [self.evidence(row, compact=True) for row in summary["trials"]]
        result = dict(version=version, **self.progress(), counts=self.public_counts(item))
        if self.config.get("practice"):
            earlier = [v for v in self.history if v < version]
            previous = earlier[-1] if earlier else None
            before = (
                read(self.version_dir(previous) / "feedback.json")["trials"] if previous else []
            )
            result.update(previous=previous, **revision(summary["trials"], before))
        return dict(**result, trials=responses)

    def evidence(self, row, *, compact=False):
        """Only post-episode outcomes and public SDK failures, plus opt-in diagnostics."""
        result = {k: row[k] for k in ("passed", "program_ok", "failed_call", "error")}
        if self.config["feedback"]:
            result.update(
                {k: row[k] for k in ("rejected_ik", "final_errors_m", "self_contact") if row.get(k)}
            )
            if not self.config.get("practice") and row.get("self_contact"):
                result["self_contact"] = {
                    k: v for k, v in row["self_contact"].items() if k != "video_s"
                }
            if "actions" in row:
                issues = []
                for a in row["actions"]:
                    if a.get("tool") == "contact_grasps":
                        issues.append(dict(call=a["index"], candidates=len(a.get("scores", ()))))
                    if a.get("uncertain"):
                        issues.append(dict(call=a["index"], uncertain=a["uncertain"]))
                    if "candidate" in a and (a["candidate"] is None or not a["boxes"]):
                        check = dict(
                            call=a["index"],
                            plan_found=a["candidate"] is not None,
                            obstacle_boxes=a["boxes"],
                        )
                        if not check["plan_found"]:
                            diagnostics = a.get("diagnostics", {})
                            keys = (
                                ("exhausted",)
                                if "exhausted" in diagnostics
                                else ("first_block", "reasons", "framed", "occluded", "blocked")
                            )
                            check.update(
                                {k: diagnostics[k] for k in keys if diagnostics.get(k) is not None}
                            )
                            if "attempted" in diagnostics:
                                for key in ("first_bound", "reach_rejections", "resume_index"):
                                    if key in diagnostics:
                                        check[key] = diagnostics[key]
                                last = diagnostics.get("last_failure", {})
                                if last:
                                    check.update(
                                        failed_segment=last["failed_segment"],
                                        failure=last["failure"],
                                    )
                            if stages := diagnostics.get("reachable"):
                                check["failed_segment"] = len(stages) - 1
                        issues.append(check)
                if issues:
                    result["checks"] = issues
            if self.config.get("practice"):
                result.update(
                    {
                        k: row[k]
                        for k in (
                            "stable",
                            "collision",
                            "lifted",
                            "released_after_lift",
                            "peak_grasp_lift_m",
                        )
                        if row.get(k) is not None
                    }
                )
            if events := row.get("events"):
                result["events"] = dict(Counter(e["event"] for e in events)) if compact else events
                if not compact and not self.config.get("practice"):
                    result["events"] = [
                        {k: v for k, v in e.items() if k not in ("peak_s", "supported")}
                        if e["event"] == "grip_ended"
                        else e
                        for e in events
                    ]
                if compact and (drift := disturbance(events)):
                    result["disturbance"] = drift
        return result

    def observe(self, field: str = ""):
        """Initial SDK observation, contract, budget and prior notes.
        Request api, task (including calibration), snapshot, budget or history separately
        for long replies. The source field exists only after your first accepted submission.
        """
        if field == "task":
            public = task_spec(self.spec["task_name"], self.spec["language"])
            return [_reply({"task": public}, field)]
        import numpy as np
        from PIL import Image

        (path,) = self.sweep(
            Path(__file__).with_name("pyrobot_snapshot.py"), self.debug / "explore", self.dev[:1]
        )
        snapshot = read(path / "source/program-result.json")
        self.initial = path
        # Backend capabilities can include motion even in an observation-only session.
        snapshot["motion_enabled"] = read(path / "pyrobot/execution.json")["motion_enabled"]
        self.methods = set(snapshot["capabilities"]["data"]["supported_apis"]) - MUJOCO_EXTENSIONS
        if not snapshot["motion_enabled"]:
            self.methods -= MOTIONS
        api = policy_contract(
            self.methods, presentation="directory" if self.config.get("tool_guide") else "inline"
        )
        for key in ("arrays", "record_fields", "entry"):
            del api[key]
        api["builtins"] = [k for k in api["builtins"] if k not in LOADERS]
        api["result"] = "Assign result on every path. A top-level default is valid."
        resumed = [self.evaluate(v) for v, item in self.history.items() if "score" not in item]
        info = dict(
            total_versions=self.config["versions"],
            max_characters=MAX_CODE,
            **(self.progress() if self.history else {}),
            history={
                version: dict(mode=v["mode"], change=v["change"], counts=self.public_counts(v))
                for version, v in self.history.items()
            },
        )
        info["budget"] = dict(
            probes_left=MAX_PROBES - len(list(self.code.glob("probe_*.py"))),
            path_checks_left=MAX_PATH_CHECKS - len(list((self.debug / "kinematics").glob("*.json")))
            if self.config["feedback"]
            else None,
        )
        if self.config.get("verification"):
            info["budget"] = dict(probes_left=0, path_checks_left=None)
        if "get_capabilities" in api["methods"]:
            api["methods"]["get_capabilities"] = api["methods"]["get_capabilities"].partition(
                " Read g1_mujoco"
            )[0]
        if self.config.get("tool_guide"):
            self.api = api
            if not field:
                api = guidance.directory(api)
        info.update(api=api, snapshot=snapshot)
        if self.history:
            info["source"] = self.program(info["selected"]).read_text()
        if resumed:
            info["resumed"] = resumed
        frames = {}
        if not field or field == "snapshot":
            views = [v for v in snapshot["views"] if v["success"]]
            for view, image in zip(
                views, sorted((path / "media/keyframes").glob("*.png")), strict=True
            ):
                with Image.open(image) as rgb:
                    frames[view["data"]["camera"]] = np.asarray(rgb)
        previews = PyRobotBridge._previews(frames, info)
        return [_reply(info, field), *previews]

    def describe(self, name: str):
        """Full signature, usage, limits, alternatives and output fields for a function or
        group listed by observe. Use sdk for all active SDK methods. Use the bare name
        for algorithms. Development tools like probe have their own MCP schemas.
        No trial or motion cost.
        """
        if not self.initial:
            raise ValueError("Call observe first")
        return _reply(guidance.describe(self.api, name.strip()))

    def check_path(self, arm: str, poses: list[list[float]]):
        """Offline sequential IK from observed initial joints for your proposed absolute TCP poses.
        Send 1–64 [x,y,z,qx,qy,qz,qw] in base_link, metres. Up to eight queries per task.
        FK residuals and necessary reach bounds only. No collision test, motion or joint solution.
        The policy cannot call this tool. An alternate seed witness never changes execution.
        """
        if (
            not self.initial
            or not poses
            or len(poses) > 64
            or (self.task / "selection.json").exists()
        ):
            raise ValueError("Requires an open development task, observe and 1-64 proposed poses")
        directory = self.debug / "kinematics"
        directory.mkdir(exist_ok=True)
        n = len(list(directory.glob("*.json")))
        if n >= MAX_PATH_CHECKS:
            raise ValueError("Kinematic query budget exhausted")
        snapshot = read(self.initial / "source/program-result.json")
        caps = snapshot["capabilities"]["data"]
        settings = read(self.initial / "pyrobot/execution.json")["solver"]
        targets = [
            dict(zip(("x", "y", "z", "qx", "qy", "qz", "qw"), p, strict=True)) for p in poses
        ]
        state = snapshot["state"]["data"][caps["arms"].index(arm)]
        repos = _repos()
        profile = repos / "pyrobotool_backend/configs/robots" / caps["robot_model"] / "profile.json"
        proc = subprocess.run(
            [
                ROOT / ".venv-pyrobot-mujoco/bin/python",
                "-B",
                ROOT / "experiments/pyrobot/preflight.py",
                profile,
                "-",
                "--iterations",
                str(settings["iterations"]),
                "--damping",
                str(settings["damping"]),
            ],
            input=json.dumps(dict(arm=arm, state=state, targets=targets), allow_nan=False),
            env=os.environ | {"PYTHONPATH": str(repos / "rosbridge"), "OPENBLAS_NUM_THREADS": "1"},
            text=True,
            capture_output=True,
        )
        if proc.returncode:
            raise ValueError(proc.stderr.strip().splitlines()[-1])
        result = json.loads(proc.stdout)
        write_json_atomic(directory / f"{n:02d}.json", dict(arm=arm, poses=poses, result=result))
        return result

    def validate(self, code, *, readonly=False):
        if not self.methods:
            raise ValueError("Call observe first")
        if (self.task / "selection.json").exists():
            raise ValueError("The development phase is closed")
        tree = validate_standalone(
            code, explain=self.config.get("practice", False), **features(self.config)
        )
        used = {
            n.attr
            for n in ast.walk(tree)
            if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id == "pyrobot"
        }
        allowed = self.methods - (MOTIONS | {"stop"}) if readonly else self.methods
        if used - allowed:
            raise ValueError(f"Unavailable SDK calls for this tool: {sorted(used - allowed)}")
        return tree

    def probe(self, code: str):
        """Run a short observation-only policy on the initial development scene (up to 3 probes)."""
        self.validate(code, readonly=True)
        n = len(list(self.code.glob("probe_*.py")))
        if n >= MAX_PROBES:
            raise ValueError("Probe budget exhausted")
        program = self.code / f"probe_{n}.py"
        program.write_text(code)
        (path,) = self.sweep(program, self.debug / f"probe_{n}", self.dev[:1])
        return self.result(path)

    def submit(self, code: str, mode: str, change: str):
        """Test a complete policy. Name the failure mode and hypothesis. Preflight errors cost no sweep."""
        if self.config.get("verification") and any(
            score["protocol_passes"] >= 4 for score in self.evaluated().values()
        ):
            raise ValueError("Verification threshold met. Report the evidence.")
        if len(self.history) >= self.config["versions"]:
            raise ValueError("Version budget exhausted. Report your findings.")
        tree = ast.dump(self.validate(code))
        mode = mode.strip().casefold()
        key = mode_key(mode)
        if not key or not change.strip():
            raise ValueError("Name the mode and a testable hypothesis")
        if sum(mode_key(v["mode"]) == key for v in self.history.values()) >= 3:
            raise ValueError("Mode budget exhausted. Record the blocker.")
        for version, item in self.history.items():
            if "score" not in item:
                raise ValueError("Interrupted sweep. Call observe to resume.")
            if ast.dump(ast.parse(self.program(version).read_text())) == tree:
                raise ValueError(f"Already tested as {version}")
        version = f"v{len(self.history):02d}"
        source = self.program(version)
        source.write_bytes(code.encode())
        self.history[version] = dict(mode=mode, change=change, sha256=sha256_file(source))
        write_json_atomic(self.ledger, self.history)
        result = self.evaluate(version)
        return _reply(result) if self.config.get("practice") else result

    @staticmethod
    def result(path):
        """A fresh trial has no active session in which to resolve an SDK array reference."""
        import numpy as np

        arrays = {p.stem: p for p in path.glob("pyrobot/run/*/arrays/*.npy")}

        def expand(item):
            ref = item.get("ref")
            if isinstance(ref, str) and ref in arrays:
                array = np.load(arrays[ref], mmap_mode="r", allow_pickle=False)
                if array.size <= 64 and array.dtype.kind in "buif" and np.isfinite(array).all():
                    return array.tolist()
            return item

        value = json.loads((path / "source/program-result.json").read_text(), object_hook=expand)
        return dict(
            result=json.dumps(value, ensure_ascii=False)[:6000],
            error=read(path / "outcome.json")["error"],
        )

    def trial(self, version, index):
        if version not in self.evaluated() or not 0 <= index < len(self.dev):
            raise ValueError("Unknown development version or trial")
        folder = self.version_dir(version)
        (path,) = self.sweep(self.program(version), folder, [self.dev[index]], read_only=True)
        return path, read(folder / "feedback.json")["trials"][index]

    def inspect_trial(self, version: str, index: int, field: str = ""):
        """Own development trial by zero-based index. Optional field: result, error,
        evidence (including events), source or (when enabled) actions.
        """
        path, row = self.trial(version, index)
        result = dict(
            **self.result(path),
            evidence=self.evidence(row),
            source=self.program(version).read_text(),
        )
        if self.config["feedback"]:
            if self.config.get("practice"):
                from pyrobot_evidence import activity, timeline

                calls = activity(path)
                result["actions"] = calls if field == "actions" else timeline(calls)
                if not field:
                    result.pop("source")
            else:
                # Tool-discovery ablation keeps the original evidence surface.
                extra = {"interval_s", "overlay", "overlay_error", "inputs", "ok"}
                result["actions"] = [
                    {k: v for k, v in c.items() if k not in extra} for c in row.get("actions", [])
                ]
        if not field and not self.config.get("practice"):
            return result
        return _reply(result, field)

    def review_evidence(
        self,
        version: str,
        index: int,
        call: int | None = None,
        event: int | None = None,
        times_s: list[float] | None = None,
    ):
        """Read a completed development recording. Use inspect_trial's version and trial index.
        Choose one selector: call (activity index for parameters, response, RGB, SAM overlay
        or before/during/after motion), event (zero-based position in evidence.events),
        or times_s (1–5 video seconds). Overview frames are samples, not contact measurements.
        """
        from pyrobot_evidence import review

        path, row = self.trial(version, index)
        return review(path, row.get("events", []), call=call, event=event, times_s=times_s)

    def finish(
        self,
        findings: str,
        skill_verdict: str,
        skill_evidence: str,
        author_measurements_ok: bool,
        consulted: list[dict[str, str]] | None = None,
        proposed_new: list[dict[str, str]] | None = None,
        proposed_edits: list[dict[str, str]] | None = None,
    ):
        """Finalize once. Grade SDK notes: useful, misleading, wrong or not-applicable.
        Optional additional grades {skill,section,verdict,evidence} for shared excerpts.
        Optional proposals {skill,title,trigger,code,evidence} or edits {skill,change,why}
        are unverified notes only. Use library filenames with .md. Supply raw, standalone
        Python for code. No solutions, private data or task-specific constants.
        Set author_measurements_ok only if the leading policy derives all scene
        measurements from runtime observations or the public contract. If unsure
        or using values measured in development, set false and explain in findings.
        """
        if (
            self.evaluated().keys() != self.history.keys()
            or (self.task / "selection.json").exists()
        ):
            raise ValueError("Development incomplete or already closed")
        if not findings.strip():
            raise ValueError("Explain the evidence for the selected policy's scene measurements")
        report = dict(
            schema_version=1,
            **self.spec,
            skill_library_sha=skill_library_sha(),
            consulted=[
                dict(
                    skill="pyrobot.md",
                    section="PyRobot SDK observations",
                    verdict=skill_verdict,
                    evidence=skill_evidence,
                ),
                *(consulted or ()),
            ],
            proposed_new=proposed_new or [],
            proposed_edits=proposed_edits or [],
        )
        if problems := validate_skill_report(report):
            raise ValueError("; ".join(problems))
        choice = select(self.evaluated())
        source = self.program(choice["version"])
        if sha256_file(source) != choice["sha256"]:
            raise ValueError("Selected source changed")
        shutil.copyfile(source, self.task / "fix_code.py")
        (self.task / "findings.md").write_text(findings)
        (self.code / "CHANGELOG.md").write_text(
            "".join(
                f"{k} — {v['mode']} {v['change']} ({v['score']['protocol_passes']}/{len(self.dev)})\n"
                for k, v in self.history.items()
            )
            + f"SELECTED {choice['version']}\n"
        )
        write_json_atomic(self.task / "skill_report.json", report)
        write_json_atomic(
            self.task / "selection.json",
            dict(choice, author_measurements_ok=author_measurements_ok),
        )
        return {k: choice[k] for k in ("version", "status", "sha256", "protocol_passes", "trials")}


def assess(worker, out):
    """After author exit, pair first and selected on the same unseen scenes."""
    from deployment import freeze, verify_bundle

    choice = read(worker.task / "selection.json")
    measurements_ok = choice.pop("author_measurements_ok", None)
    if choice != select(worker.evaluated()):
        raise ValueError("Selection no longer matches the development ledger")
    selected, initial = worker.task / "fix_code.py", worker.program("v00")
    seeds = out / "blind-seeds.json"
    if sha256_file(seeds) != worker.config["blind_sha256"]:
        raise ValueError("Sealed blind set changed")
    if (
        sha256_file(selected) != choice["sha256"]
        or sha256_file(initial) != worker.history["v00"]["sha256"]
    ):
        raise ValueError("Policy changed after development")
    (manifest,) = worker.task.glob("validation/runs/*/manifest.json")
    history = read(manifest)
    identity = history["identity"]
    if (
        history["status"] != "complete"
        or identity["code_sha256"] != choice["sha256"]
        or identity["simulation_sha256"] != worker.config["simulation"]
        or identity["seeds"] != heldout_seeds(out / "campaign")
    ):
        raise ValueError("Historical results do not match the selected run")

    def score(rows):
        return dict(passes=sum(bool(r["protocol_success"]) for r in rows), trials=len(rows))

    def blind(program, name):
        runs = worker.sweep(program, out / "blind" / name, read(seeds))
        return runs, [read(path / "outcome.json") for path in runs]

    runs, outcomes = blind(selected, "selected")
    first = outcomes if choice["version"] == "v00" else blind(initial, "first")[1]
    check = read(worker.debug / "check.json")["trials"]
    parts = dict(
        development=dict(passes=choice["protocol_passes"], trials=choice["trials"]),
        check=score(check),
        history=score(
            [
                dict(protocol_success=r["task_success"] and r["program_ok"])
                for r in history["results"].values()
            ]
        ),
        blind=score(outcomes),
    )

    # Evidence of success on each split is not a reliability or hardware qualification.
    def flagged(row):
        return bool(row["collision"] or row.get("self_contact"))

    def contacts(paths):
        return sum(flagged(read(p / "evaluation/protocol.json")) for p in paths)

    flags = dict(
        development=choice["contact_flags"],
        check=sum(map(flagged, check)),
        history=contacts(Path(r["run_dir"]) for r in history["results"].values()),
        blind=contacts(runs),
    )
    replicated = all(part["passes"] for part in parts.values())
    eligible = replicated and not any(flags.values()) and measurements_ok is True
    result = dict(
        scope="simulation_only",
        sha256=choice["sha256"],
        first_blind=score(first),
        selected=parts,
        replicated=replicated,
        author_measurements_ok=measurements_ok,
        contact_flags=flags,
        freeze_eligible=eligible,
    )
    report_path = out / "assessment.json"
    write_json_atomic(report_path, result)
    if eligible:
        source = next(path for path, row in zip(runs, outcomes) if row["protocol_success"])
        (session,) = source.glob("pyrobot/run/*/session.json")
        bundle = out / "frozen"
        if not bundle.exists():
            freeze(
                selected,
                session,
                bundle,
                evidence=[report_path, out / "experiment.json", seeds, worker.task / "findings.md"],
            )
        else:
            hashes = verify_bundle(bundle)["sha256"]
            if hashes["policy.py"] != choice["sha256"] or hashes[
                "evidence-0-assessment.json"
            ] != sha256_file(report_path):
                raise ValueError("Frozen policy or assessment changed")
    print(json.dumps(result))


def main():
    worker = Worker(Path(sys.argv[1]))
    os.environ.update(worker.env)
    if "--assess" in sys.argv:
        assess(worker, Path(sys.argv[1]))
        return
    if "--check" in sys.argv:
        results = worker.sweep(
            worker.task / "fix_code.py", worker.debug / "holdout", worker.settings["unseen_seeds"]
        )
        write_json_atomic(worker.debug / "check.json", report(results))
        return
    from mcp.server.fastmcp import FastMCP

    from cap_harness.pyrobot.fix import tool_names

    service = FastMCP("simulation")
    for name in tool_names(worker.config):
        service.tool(structured_output=False)(getattr(worker, name))
    service.run()


if __name__ == "__main__":
    main()
