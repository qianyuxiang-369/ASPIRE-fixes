"""Budgeted S2 policy generation and evaluation on the four packaged Dev smoke cases."""

from __future__ import annotations

import ast
import datetime as dt
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from cap_harness.api import CapApi
from cap_harness.registry import TABLETOP_S2_PUBLIC_TOOL_NAMES, ToolRegistry
from cap_harness.runtime import _ProgramValidator
from cap_harness.tabletop_s2.adapter import TabletopS2Adapter, verify_runtime
from cap_harness.tabletop_s2.registry import TabletopS2TaskRegistry

ROOT = Path(__file__).resolve().parents[2]
DRIVER = Path(__file__).resolve()
RUN_ROOT = DRIVER.parent
VENV_PY = ROOT / "third_party/Fenglong_EdenSim/.venv-tabletop/bin/python"
SUITE = "dev_smoke_4"
SEED = 1
MODEL = "deepseek-v4.1-flash-1017"
MAX_MODEL_CALLS = 25
MAX_STAGE_C_SECONDS = 90 * 60
CASES = (0, 1, 2, 3)

SYSTEM_PROMPT = """Write Python code for the ASPIRE robot policy executor. Output exactly one
fenced Python code block and assign a result variable. Public tools are already in scope.
Use only import math, with no private attributes, filesystem, network or simulation state.
Plan for safe, bounded motion and use measured observations to diagnose failures."""

BOOL_FIELDS = (
    "pick_lift_ok", "rotary", "regrasp_lift_ok", "spindle", "torso_ok",
    "right_park_ok", "contact_ok", "base_ok",
)
TERMINATIONS = {
    "program_error", "program_completed", "task_succeeded", "step_limit",
    "environment_terminated", "environment_truncated",
}
TOOL_ERRORS = {
    "ik_failed", "planning_failed", "controller_failed", "invalid_request",
    "unsupported", "not_found", "timeout", "execution_failed",
}


def tool_docs() -> str:
    api = CapApi(TabletopS2Adapter())
    registry = api.register_tools(ToolRegistry(public_extension_allowlist=TABLETOP_S2_PUBLIC_TOOL_NAMES))
    lines = []
    for spec in registry.all_specs(public_only=True):
        signature = inspect.signature(spec.function)
        docs = inspect.getdoc(spec.function) or ""
        lines.append(f"{spec.name}{signature}\n{docs}\n")
    return "\n".join(lines)


def user_prompt_cold() -> str:
    return """# Fixed S2 precision assembly, scene_v7
The casting is a 95 mm flat disk initially face-up on the tabletop. Pick it, lift at least
100 mm, orient it to the turntable and release it in a stable B1/B2 seat, then re-grasp,
lift at least 75 mm, and insert and release it at rest in the horizontal spindle fixture.
The torso's measured sum must stay within 30 degrees and its command sum within 29.5 degrees.
Right arm parked, no base motion or unintended contacts. The rotary clock window is ±0.2901°.

Use the two onboard RGB-D cameras (s2_head_rgbd and s2_wrist_d405), calibrated intrinsics
and camera pose, encoders, wrist wrench and jaw stroke. Estimate yaw from asymmetric casting
features using supported segmentation and point clouds in base_link; a circular outline alone
cannot determine clock. Use the face normal and a visible asymmetric feature to resolve frame
orientation and re-observe at the fixture to check alignment. Pose quaternions are WXYZ.
For held transfers, supply the current estimated casting pose to the dedicated 10-DoF tools.
Move to collision-free intermediate poses before small intended contact segments. Re-observe
after failure, and never invent missing fixture coordinates or use a fixed per-case lookup.
Jaw command 1.0 opens and 0.0 closes.

# Actual public signatures and documentation
""" + tool_docs()


def stage_row(record: dict) -> dict:
    diagnostics = record.get("diagnostics", {})
    outcome = record.get("outcome", {})
    termination = outcome.get("termination_reason")
    result = {"case": int(record["case"]), "program_ok": outcome.get("program_ok") is True,
              "termination": termination if termination in TERMINATIONS else "infrastructure_error",
              "full": outcome.get("task_success") is True}
    for field in BOOL_FIELDS:
        value = diagnostics.get(field)
        result[field] = value if type(value) is bool else None
    result["tool_failures"] = [code for code in sorted(TOOL_ERRORS)
                               if code in record.get("tool_failures", ())]
    return result


def messages_for(version: str, history: list[dict]) -> list[dict]:
    prompt = user_prompt_cold()
    if history:
        previous = history[-1]
        evidence = json.dumps([stage_row(row) for row in previous["records"]], indent=2)
        prompt += (f"\n# Revision {version}\nUse these coarse Dev stage outcomes and tool error "
                   f"codes to improve the policy.\n{evidence}\n"
                   f"Previous policy:\n```python\n{previous['program']}\n```\n")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]


def validated_program(content: str) -> str:
    match = re.fullmatch(r"\s*```python\s*\n(.*?)```\s*", content, re.DOTALL)
    code = (match.group(1) if match else content).strip()
    if not code:
        raise ValueError("empty program")
    tree = ast.parse(code, mode="exec")
    _ProgramValidator().visit(tree)
    return code + "\n"


def model_request() -> None:
    """Request in a child process so the parent can enforce a wall-clock deadline."""
    import requests

    payload = json.load(sys.stdin)
    url = os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions"
    try:
        reply = requests.post(
            url, headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            json=payload["request"], timeout=payload["timeout"],
        )
    except requests.Timeout:
        print(json.dumps({"status": "timeout"}))
        return
    if not reply.ok:
        print(json.dumps({"status": "http_error", "http_status": reply.status_code}))
        return
    data = reply.json()
    choice = data["choices"][0]
    print(json.dumps({"status": "ok", "content": choice["message"].get("content") or "",
                      "finish": choice.get("finish_reason"), "usage": data.get("usage", {})}))


class CampaignStop(RuntimeError):
    pass


class Campaign:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.started = time.monotonic()
        self.model_calls = 0
        self.timeouts = 0
        self.model_seconds = 0.0
        self.sim_seconds = 0.0

    def remaining(self, cap: int) -> float:
        remaining = min(float(cap), MAX_STAGE_C_SECONDS - (time.monotonic() - self.started))
        if remaining <= 0:
            raise CampaignStop("global wall-clock budget exhausted")
        return remaining

    def log(self, event: str, **fields) -> None:
        row = {"t": dt.datetime.now(dt.timezone.utc).isoformat(), "event": event, **fields}
        line = json.dumps(row, ensure_ascii=False)
        with (self.directory / "gen_log.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    def generate(self, version: str, history: list[dict]) -> str:
        messages = messages_for(version, history)
        round_path = self.directory / version
        (round_path / "prompt.json").write_text(json.dumps(messages, ensure_ascii=False, indent=2))
        while self.model_calls < MAX_MODEL_CALLS:
            seconds = self.remaining(600)
            self.model_calls += 1
            call = self.model_calls
            self.log("model_call", call=call, version=version)
            request = {"model": MODEL, "messages": messages, "temperature": 0.2,
                       "max_tokens": 32768, "reasoning_effort": "medium"}
            started = time.monotonic()
            try:
                completed = subprocess.run(
                    [str(VENV_PY), str(DRIVER), "--model-request"],
                    input=json.dumps({"request": request, "timeout": seconds}),
                    capture_output=True, text=True, timeout=seconds, cwd=ROOT,
                )
                if completed.returncode:
                    raise CampaignStop(f"model subprocess failed on call {call}")
                response = json.loads(completed.stdout)
            except subprocess.TimeoutExpired:
                response = {"status": "timeout"}
            finally:
                self.model_seconds += time.monotonic() - started
            (round_path / f"reply-{call:02d}.json").write_text(json.dumps(response, ensure_ascii=False))
            self.log("model_reply", call=call, version=version, status=response["status"],
                     finish=response.get("finish"), usage=response.get("usage"))
            if response["status"] == "timeout":
                self.timeouts += 1
                if self.timeouts >= 2:
                    raise CampaignStop("two consecutive model timeouts")
                continue
            self.timeouts = 0
            if response["status"] != "ok":
                raise CampaignStop(f"model request failed with HTTP {response.get('http_status')}")
            try:
                return validated_program(response["content"])
            except (ValueError, SyntaxError):
                if len(messages) == 2:
                    messages.append({"role": "user", "content":
                        "The previous output was empty or invalid. Think briefly and output only one "
                        "complete fenced Python program using the documented tools."})
        raise CampaignStop("model-call budget exhausted during generation")

    def episode(self, round_path: Path, program: Path, case: int) -> dict:
        seconds = self.remaining(1200)
        episode = round_path / f"case-{case:02d}"
        episode.mkdir()
        cmd = [str(VENV_PY), "-m", "cap_harness.cli", "run", "--benchmark", "tabletop_s2",
               "--suite", SUITE, "--task-id", str(case), "--seed", str(SEED),
               "--program", str(program), "--output-root", str(episode), "--no-videos"]
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("OPENAI_", "LLM_")) and not key.endswith(("_API_KEY", "_TOKEN"))}
        env.update(MUJOCO_GL="egl", PYTHONDONTWRITEBYTECODE="1")
        self.log("episode_started", version=round_path.name, case=case)
        started = time.monotonic()
        try:
            with (episode / "process.log").open("w", encoding="utf-8") as stream:
                finished = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                          timeout=seconds, cwd=ROOT, env=env)
        except subprocess.TimeoutExpired as exc:
            raise CampaignStop(f"{round_path.name} case {case} evaluation timed out") from exc
        finally:
            self.sim_seconds += time.monotonic() - started
        outcomes = list(episode.glob(f"tabletop_s2/{SUITE}/{case:02d}-*/{SEED:04d}/run-*/outcome.json"))
        if len(outcomes) != 1:
            raise CampaignStop(f"{round_path.name} case {case} missing or ambiguous outcome.json")
        outcome = json.loads(outcomes[0].read_text())
        termination = outcome.get("termination_reason")
        expected_exit = 0 if outcome.get("program_ok") is True else 1
        if finished.returncode != expected_exit or termination not in TERMINATIONS:
            raise CampaignStop(f"{round_path.name} case {case} infrastructure error")
        result_path = outcomes[0].parent
        diagnostics_path = result_path / "evaluation/success_diagnostics.json"
        if not diagnostics_path.is_file():
            raise CampaignStop(f"{round_path.name} case {case} missing scoring diagnostics")
        tool_failures = set()
        for trace in (result_path / "trace/calls").glob("*/output.json"):
            row = json.loads(trace.read_text())
            error = row.get("error") if isinstance(row, dict) else None
            code = error.get("code") if isinstance(error, dict) else None
            if isinstance(code, str) and code in TOOL_ERRORS:
                tool_failures.add(code)
        return {"case": case, "outcome": outcome, "diagnostics": json.loads(diagnostics_path.read_text()),
                "tool_failures": sorted(tool_failures), "path": str(result_path.relative_to(ROOT))}

    def run(self) -> int:
        history = []
        stopped = "completed"
        try:
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            self.log("campaign_started", revision=revision, suite=SUITE, seed=SEED,
                     call_cap=MAX_MODEL_CALLS, wall_cap_s=MAX_STAGE_C_SECONDS)
            for version in ("v01", "v02", "v03", "v04"):
                if self.model_calls >= MAX_MODEL_CALLS:
                    stopped = "model-call budget exhausted"
                    break
                self.remaining(600)
                directory = self.directory / version
                directory.mkdir()
                program = directory / f"{version}.py"
                code = self.generate(version, history)
                program.write_text(code)
                self.log("program_saved", version=version)
                record = {"version": version, "program": code, "records": []}
                history.append(record)
                for case in CASES:
                    episode = self.episode(directory, program, case)
                    record["records"].append(episode)
                    self.log("episode", version=version, **stage_row(episode))
                    (directory / "summary.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
        except (CampaignStop, ValueError, OSError) as exc:
            stopped = str(exc)
            self.log("campaign_stop", reason=stopped)
        finally:
            result = {"status": stopped, "model": MODEL, "model_calls": self.model_calls,
                      "wall_s": round(time.monotonic() - self.started, 2),
                      "model_seconds": round(self.model_seconds, 2),
                      "simulation_seconds": round(self.sim_seconds, 2),
                      "rounds": [{"version": row["version"], "stages": [stage_row(r) for r in row["records"]]}
                                 for row in history]}
            (self.directory / "final_summary.json").write_text(json.dumps(result, indent=2))
        return 0 if stopped == "completed" else 1


def main() -> int:
    if sys.argv[1:] == ["--model-request"]:
        model_request()
        return 0
    registry = TabletopS2TaskRegistry()
    verify_runtime(registry.root)
    manifest = registry._manifest_path(SUITE)
    expected = ROOT / "src/cap_harness/tabletop_s2/layouts/tabletop_s2_dev_smoke_4.json"
    if manifest.resolve() != expected.resolve():
        raise RuntimeError("Stage C requires the packaged Dev smoke manifest")
    cases, _ = registry._manifest(SUITE)
    if tuple(case["id"] for case in cases) != CASES:
        raise RuntimeError("unexpected Dev smoke IDs")
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = RUN_ROOT / f"campaign-{now}"
    directory.mkdir()
    return Campaign(directory).run()


if __name__ == "__main__":
    raise SystemExit(main())
