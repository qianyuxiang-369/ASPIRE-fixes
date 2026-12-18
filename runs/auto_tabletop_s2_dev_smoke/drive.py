"""Budgeted S2 policy generation and evaluation on the four packaged Dev smoke cases."""

from __future__ import annotations

import ast
from collections import Counter
import datetime as dt
from functools import wraps
import inspect
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import tempfile
from unittest.mock import patch
from urllib.parse import urlsplit

from cap_harness.api import CapApi
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.registry import TABLETOP_S2_PUBLIC_TOOL_NAMES, ToolRegistry
from cap_harness.runtime import ProgramExecutionResult, ProgramExecutor, _ProgramValidator, _SAFE_BUILTINS
from cap_harness.tabletop_s2.adapter import (
    JAW_STROKE_M, PICK_LIFT_MIN_M, REGRASP_LIFT_MIN_M, RIGHT_PARK_TOL_RAD,
    SCHEDULER_DT_S, TICKS_PER_CONTROL, TORSO_PITCH_MAX_RAD, TabletopS2Adapter, verify_runtime,
)
from cap_harness.tabletop_s2.perception import is_casting_query
from cap_harness.tabletop_s2.registry import TabletopS2TaskRegistry

ROOT = Path(__file__).resolve().parents[2]
DRIVER = Path(__file__).resolve()
RUN_ROOT = DRIVER.parent
VENV_PY = ROOT / "third_party/Fenglong_EdenSim/.venv-tabletop/bin/python"
SUITE = "dev_smoke_4"
SEED = 1
MODEL = "deepseek-v4.1-flash-1017"
MAX_MODEL_CALLS = 25
MAX_ROUND_CALLS = 4
MAX_STAGE_C_SECONDS = 90 * 60
MAX_CONTROL_STEPS = 1499
SETTLE_TICKS = round(0.4 / SCHEDULER_DT_S)
BASELINE = "024324fe761da56fc2050130597f2df3670bf531"
CASES = (0, 1, 2, 3)
EXCLUDED_TOOLS = frozenset({"go_home", "tabletop_s2.navigate_to_pose"})
ACTION_TOOLS = frozenset({
    "tabletop_s2.transit_10dof", "tabletop_s2.move_line_10dof", "tabletop_s2.look_at",
    "close_gripper", "open_gripper", "move_to_pose", "move_to_joints", "move_synchronized",
    "set_gripper", "set_grippers", "step", "execute_trajectory", "tabletop_s2.move_torso",
    "tabletop_s2.reset_torso",
})

UNAVAILABLE_BUILTINS = frozenset({"isinstance", "hasattr", "getattr", "callable"})
BUILTINS = ", ".join(sorted(n for n in _SAFE_BUILTINS if not n.startswith("_")))
SYSTEM_PROMPT = f"""Write one Python program in a fenced Python block and assign result.
The available Python built-ins are {BUILTINS}. Only import math without an alias.
Do not use identifiers beginning with an underscore (including a discard variable), private attributes,
isinstance, hasattr, getattr, callable, or go_home. No filesystem, network, or simulator state.
Do not catch Exception silently. Check typed results directly and return an explicit stage label.
Example for public localization:
    res = localize_object("silver metal disk", camera_name="s2_head_rgbd", target_frame="base_link")
    if res.ok:
        pose = res.geometry.pose
        result = {{"ok": True, "stage": "localized"}}
    else:
        result = {{"ok": False, "stage": "localize_failed"}}
"""
POLICY_STAGES = frozenset({
    "observe_failed", "localize_failed", "localized", "pregrasp_failed", "pregrasp_reached",
    "grasp_failed", "lift_failed", "rotary_failed", "regrasp_failed", "spindle_failed", "complete",
})
STAGE_ALIASES = {
    "move_above_casting_failed": "pregrasp_failed",
    "pre_grasp_unreachable": "pregrasp_failed",
    "pre_grasp_failed": "pregrasp_failed",
    "casting_not_found": "localize_failed",
    "casting_not_localized": "localize_failed",
}

BOOL_FIELDS = (
    "pick_lift_ok", "rotary", "regrasp_lift_ok", "spindle", "torso_ok",
    "right_park_ok", "contact_ok", "base_ok",
)
TERMINATIONS = {
    "program_error", "program_completed", "task_succeeded", "step_limit",
    "environment_terminated", "environment_truncated", "safety_interlock",
}
TOOL_ERRORS = {
    "ik_failed", "planning_failed", "controller_failed", "invalid_request",
    "unsupported", "not_found", "timeout", "execution_failed", "point_cloud_failed",
    "no_segmentation", "perception_failed", "provider_unavailable", "safety_interlock", "step_limit",
}
TOOL_REASONS = {
    "perception_failed": {"casting_size_mismatch"},
    "point_cloud_failed": {"mask_has_no_valid_depth", "projection_failed"},
    "planning_failed": {"goal_in_collision", "start_in_collision", "clearance_check_failed", "no_path",
                        "invalid_joint_target", "ik_branch_jump", "step_budget_exceeded"},
    "ik_failed": {"goal_ik_failed", "waypoint_ik_failed", "goal_fk_mismatch"},
    "timeout": {"planning_timeout", "joint_convergence_timeout"},
}
SAFETY_FLAGS = ("torso_ok", "right_park_ok", "contact_ok", "base_ok")
PROGRAM_ERRORS = {"ValueError", "TypeError", "IndexError", "KeyError", "NameError", "AttributeError",
                  "ZeroDivisionError", "AssertionError", "RuntimeError"}


def tool_docs(allowed: frozenset[str] | None = None) -> str:
    api = CapApi(TabletopS2Adapter())
    registry = api.register_tools(ToolRegistry(public_extension_allowlist=TABLETOP_S2_PUBLIC_TOOL_NAMES))
    lines = []
    for spec in registry.all_specs(public_only=True):
        if spec.name in EXCLUDED_TOOLS or (allowed is not None and spec.name not in allowed):
            continue
        signature = inspect.signature(spec.function)
        docs = inspect.getdoc(spec.function) or ""
        lines.append(f"{spec.name}{signature}\n{docs}\n")
    return "\n".join(lines)


PICK_LIFT_TOOLS = frozenset({
    "get_observation", "get_robot_state", "localize_object", "close_gripper",
    "tabletop_s2.get_wrist_wrench", "tabletop_s2.transit_10dof", "tabletop_s2.move_line_10dof",
})


def pick_lift_messages(query: str, example: str) -> list[dict]:
    prompt = f"""Write an observation-only pick and lift for dev_smoke_4 case 0 using this runnable example.
Use the head camera and query {query!r}. Stop after the vertical lift, with the gripper closed.
Keep XY and orientation fixed during descent and lift. Use normal collision checks for free
motion. Only the short vision-aligned engagement and support breakaway use the intended-contact
option. Supply the latest estimated payload pose for the clearance-checked lift.
The example's slight downward tool pitch keeps the rear gripper housing clear of the tabletop
while the pads engage. Preserve it throughout the vertical segments.
Use the encoder TCP and normalized primary jaw opening plus wrist force/torque as observations.
A successful close command alone does not establish grip. Check for blocked closure before lifting
and report measured jaw opening and wrist load change after lifting. Final scoring is external.
Use only these calls, once per movement stage, and halt on a failed result.

Executable example
```python
{example}```

Public signatures
{tool_docs(PICK_LIFT_TOOLS)}
"""
    return [{"role": "system", "content": SYSTEM_PROMPT.split("Example for public localization:")[0]},
            {"role": "user", "content": prompt}]


def public_tool_names() -> frozenset[str]:
    registry = CapApi(TabletopS2Adapter()).register_tools(
        ToolRegistry(public_extension_allowlist=TABLETOP_S2_PUBLIC_TOOL_NAMES)
    )
    return frozenset(spec.name for spec in registry.all_specs(public_only=True)) - EXCLUDED_TOOLS


def user_prompt_cold() -> str:
    return """# Fixed S2 precision assembly, scene_v7
The casting is a 95 mm flat disk initially face-up on the tabletop. Pick it, lift at least
100 mm, orient it to the turntable and release it in a stable B1/B2 seat, then re-grasp,
lift at least 75 mm, and insert and release it at rest in the horizontal spindle fixture.
The torso's measured sum must stay within 30 degrees and its command sum within 29.5 degrees.
Right arm parked, no base motion or unintended contacts. The rotary clock window is ±0.2901°.
The executor stops at the first safety violation and the full episode may use at most
1499 control steps (40 ms each), including head motion, gripper actions and a final 10-step scoring settle.
After a failed action inspect res.error and res.steps_executed before deciding whether to retry.

Use the two onboard RGB-D cameras (s2_head_rgbd and s2_wrist_d405), calibrated intrinsics
and camera pose, encoders, wrist wrench and jaw stroke. Estimate yaw from asymmetric casting
features using supported segmentation and point clouds in base_link; a circular outline alone
cannot determine clock. Use the face normal and a visible asymmetric feature to resolve frame
orientation and re-observe at the fixture to check alignment. Pose quaternions are WXYZ.
For held transfers, supply the current estimated casting pose to the dedicated 10-DoF tools.
Move to collision-free intermediate poses before small intended contact segments. Re-observe
after failure, and never invent missing fixture coordinates or use a fixed per-case lookup.
Jaw command 1.0 opens and 0.0 closes.
For the initial casting, try "silver metal disk" or "silver circular casting lying flat on the tabletop".
If localization reports casting_size_mismatch, the measured cloud does not fit a 95 mm disk.
Change the query or view before planning. A plausible bounding box alone cannot confirm identity or yaw.

Example of serializing a public encoder pose (build the actual goal from observations):
    tcp = get_robot_state().end_effector_poses["primary"]
    target = {"position": [float(v) for v in tcp.position], "frame": "base_link",
              "quaternion_wxyz": [float(v) for v in tcp.quaternion_wxyz]}
Use exactly one of rpy_deg and quaternion_wxyz. Both target_pose and payload_pose are base_link
poses. The payload pose describes the current observed or estimated casting, not its destination.
tabletop_s2.look_at(x, y, z) only commands the head to aim at a base_link point. Re-observe
and check the image or mask to confirm that the desired feature is in view.
    wrench = tabletop_s2.get_wrist_wrench()
    fx, fy, fz = wrench["force_N"]
    tx, ty, tz = wrench["torque_Nm"]
    sample_time = wrench["t_s"]
Wrist vectors are in the sensor frame. Compare against a local unloaded baseline and use
the calibrated frame when projecting onto a base_link assembly axis.

# Actual public signatures and documentation
""" + tool_docs()


def nonnegative_int(value):
    return value if type(value) is int and value >= 0 else None


def clean_action(action, public_tools, *, failed):
    if not isinstance(action, dict) or action.get("tool") not in public_tools:
        return None
    allowed = {"tool": action["tool"], "control_step": nonnegative_int(action.get("control_step"))}
    if failed:
        code, reason = action.get("code"), action.get("reason")
        if not isinstance(code, str) or code not in TOOL_ERRORS:
            return None
        allowed.update(code=code, reason=reason if isinstance(reason, str)
                       and reason in TOOL_REASONS.get(code, ()) else code)
    return allowed


def clean_telemetry(value):
    if not isinstance(value, dict):
        return None
    result = {}
    for name, n, digits in (("tcp_position_m", 3, 4), ("tcp_quaternion_wxyz", 4, 4),
                            ("force_N", 3, 2), ("torque_Nm", 3, 3), ("jaw_stroke_opening_mm", 1, 2),
                            ("wrench_sample_s", 1, 3), ("rejected_casting_extents_m", 3, 4),
                            ("accepted_casting_extents_m", 3, 4)):
        numbers = value.get(name)
        if n == 1:
            numbers = [numbers]
        if (isinstance(numbers, (tuple, list)) and len(numbers) == n
                and all(type(v) in (float, int) and math.isfinite(v) for v in numbers)):
            rounded = [round(v, digits) for v in numbers]
            result[name] = rounded[0] if n == 1 else rounded
    return result or None


def stage_row(record: dict) -> dict:
    diagnostics = record.get("diagnostics", {})
    outcome = record.get("outcome", {})
    termination = record.get("stop_reason") or outcome.get("termination_reason")
    result = {"case": int(record["case"]), "program_ok": outcome.get("program_ok") is True,
              "termination": termination if termination in TERMINATIONS else "infrastructure_error",
              "full": outcome.get("task_success") is True}
    for field in BOOL_FIELDS:
        value = diagnostics.get(field)
        result[field] = value if type(value) is bool else None
    result["policy_stage"] = public_stage(record.get("policy_stage"))
    result["tool_failures"] = [code for code in sorted(TOOL_ERRORS)
                               if code in record.get("tool_failures", ())]
    public_tools = public_tool_names()
    result["tool_failure_details"] = []
    for detail in record.get("tool_failure_details", ()):
        name, code, reason, count = (detail.get(key) for key in ("tool", "code", "reason", "count"))
        if (isinstance(name, str) and name in public_tools and isinstance(code, str)
                and code in TOOL_ERRORS and type(count) is int and count > 0
                and isinstance(reason, str) and (reason == code or reason in TOOL_REASONS.get(code, ()))):
            result["tool_failure_details"].append(
                {"tool": name, "code": code, "reason": reason, "count": count}
            )
    steps = record.get("control_steps", outcome.get("steps_executed"))
    result["control_steps"] = steps if type(steps) is int and steps >= 0 else None
    result["step_source"] = record.get("step_source") if record.get("step_source") in (
        "plant_control_periods", "historical_recorder") else None
    for key in ("last_successful_action", "first_failed_action"):
        result[key] = clean_action(record.get(key), public_tools, failed=key == "first_failed_action")
    result["public_telemetry"] = clean_telemetry(record.get("public_telemetry"))
    event = record.get("safety_event")
    result["safety_event"] = {
        "violated": [flag for flag in SAFETY_FLAGS if flag in event.get("violated", ())],
        "control_step": nonnegative_int(event.get("control_step")),
    } if isinstance(event, dict) else None
    error = record.get("program_error_type")
    result["program_error_type"] = error if isinstance(error, str) and error in PROGRAM_ERRORS else None
    return result


def messages_for(version: str, history: list[dict]) -> list[dict]:
    prompt = user_prompt_cold()
    if history:
        prompt += f"\n# Revision {version}\n"
        previous = next((row for row in reversed(history) if row.get("program")), None)
        if previous:
            evidence = json.dumps([stage_row(row) for row in previous["records"]], indent=2)
            prompt += ("Use these Dev milestones, stop reasons and public telemetry to improve "
                       f"the policy. Null means unobserved. Do not key behavior on Dev case IDs.\n{evidence}\n"
                       f"Previous policy:\n```python\n{previous['program']}\n```\n")
        if history[-1].get("generation_exhausted"):
            prompt += f"Prior generation round returned no valid program within {MAX_ROUND_CALLS} calls. "
            prompt += "Return a short complete Python program with an explicit result.\n"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]


class ProgramRejected(ValueError):
    pass


class CampaignValidator(_ProgramValidator):
    """Apply campaign-specific checks without changing the executor sandbox."""

    def visit(self, node):
        try:
            return super().visit(node)
        except ProgramRejected:
            raise
        except ValueError as exc:
            name = getattr(node, "id", getattr(node, "attr", type(node).__name__))
            raise ProgramRejected(f"line {getattr(node, 'lineno', 1)}, {name}: {exc}") from exc

    def visit_Name(self, node):
        if node.id in UNAVAILABLE_BUILTINS or node.id == "go_home":
            raise ValueError("unavailable in the fixed S2 policy contract")
        super().visit_Name(node)

    def visit_Attribute(self, node):
        if node.attr == "navigate_to_pose":
            raise ValueError("base navigation is unavailable in the fixed S2 policy contract")
        super().visit_Attribute(node)

    def visit_FunctionDef(self, node):
        if node.name.startswith("_"):
            raise ProgramRejected(f"line {node.lineno}, {node.name}: function names cannot begin with _")
        self.generic_visit(node)

    def visit_arg(self, node):
        if node.arg.startswith("_"):
            raise ProgramRejected(f"line {node.lineno}, {node.arg}: parameters cannot begin with _")
        self.generic_visit(node)

    def visit_ExceptHandler(self, node):
        if node.type is None:
            raise ProgramRejected(f"line {node.lineno}, except: broad bare handler must use a named exception")
        caught = node.type.elts if isinstance(node.type, ast.Tuple) else (node.type,)
        broad = any(kind is None or isinstance(kind, ast.Name)
                    and kind.id in {"Exception", "BaseException"} for kind in caught)
        if broad:
            logged = any(
                isinstance(stmt, ast.Raise) or isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name)
                and stmt.value.func.id == "print" and stmt.value.args
                for stmt in node.body
            )
            if not logged:
                raise ProgramRejected(
                    f"line {node.lineno}, except: broad exception handler must log an error or re-raise"
                )
        self.generic_visit(node)


def validated_program(content: str) -> str:
    match = re.fullmatch(r"\s*```python\s*\n(.*?)```\s*", content, re.DOTALL)
    code = (match.group(1) if match else content).strip()
    if not code:
        raise ProgramRejected("no source lines: empty program")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ProgramRejected(f"line {exc.lineno}, column {exc.offset}: Python syntax: {exc.msg}") from exc
    CampaignValidator().visit(tree)
    return code + "\n"


def atomic_record(path: Path, value: dict | list) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        temp = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def child_exit_status(proc: subprocess.Popen) -> dict:
    code = proc.returncode
    return {"returncode": code, "signal": -code if code is not None and code < 0 else None}


def public_stage(value):
    if not isinstance(value, str):
        return None
    stage = STAGE_ALIASES.get(value, value)
    return stage if stage in POLICY_STAGES else None


def failure_evidence(run_path: Path) -> tuple[list[str], list[dict], str | None]:
    counts = Counter()
    public_tools = {name.replace(".", "-").replace("_", "-"): name for name in public_tool_names()}
    for path in (run_path / "trace/calls").glob("*/output.json"):
        row = json.loads(path.read_text())
        error = row.get("error") if isinstance(row, dict) else None
        code = error.get("code") if isinstance(error, dict) else None
        name = public_tools.get(path.parent.name.split("-", 2)[-1])
        if name is None or not isinstance(code, str) or code not in TOOL_ERRORS:
            continue
        reason = safe_tool_reason(code, error.get("details"), error.get("message"))
        counts[(name, code, reason)] += 1
    program_result = run_path / "source/program-result.json"
    typed_result = json.loads(program_result.read_text()).get("result") if program_result.is_file() else None
    stage = typed_result.get("stage") if isinstance(typed_result, dict) else None
    details = [{"tool": tool, "code": code, "reason": reason, "count": count}
               for (tool, code, reason), count in sorted(counts.items())]
    return sorted({e["code"] for e in details}), details, public_stage(stage)


def safe_tool_reason(code, details=None, message=None):
    reason = details.get("reason") if isinstance(details, dict) else None
    if isinstance(reason, str) and reason in TOOL_REASONS.get(code, ()):
        return reason
    if code == "point_cloud_failed":
        if isinstance(message, str) and "no pixels with valid positive depth" in message:
            return "mask_has_no_valid_depth"
        return "projection_failed"
    return code


def replay_casting_boxes(run_path: Path) -> dict | None:
    """Recover only measured dimensions, preserving the original accept/reject decision."""
    boxes = {}
    for path in sorted((run_path / "trace/calls").glob("*-localize-object/output.json")):
        row = json.loads(path.read_text())
        if not isinstance(row, dict):
            continue
        error = row.get("error") or {}
        details = error.get("details") or {}
        if details.get("reason") == "casting_size_mismatch":
            boxes.setdefault("rejected_casting_extents_m", details.get("extents_m"))
        elif row.get("ok") is True:
            label = (row.get("segmentation") or {}).get("label")
            if isinstance(label, str) and is_casting_query(label):
                extents = (row.get("geometry") or {}).get("extents") or {}
                values = extents.get("$array_inline")
                if isinstance(values, list) and all(type(x) in (float, int) for x in values):
                    boxes["accepted_casting_extents_m"] = sorted(values, reverse=True)
    return clean_telemetry(boxes)


def replay_dev_record(run_path: Path, case: int) -> dict:
    """Read prior Dev traces without replaying motion or inventing absent telemetry."""
    if SUITE not in run_path.parts or case not in CASES:
        raise ValueError("offline replay accepts packaged Dev smoke artifacts only")
    codes, details, stage = failure_evidence(run_path)
    calls = json.loads((run_path / "source/program-result.json").read_text()).get("calls", [])
    last = next((row for row in reversed(calls) if row.get("ok") is True
                 and row.get("tool") in ACTION_TOOLS), None)
    first = next((row for row in calls if row.get("ok") is False), None)
    if first and first.get("failure_code") in TOOL_ERRORS:
        tool, code = first["tool"], first["failure_code"]
        reason = safe_tool_reason(code, message=first.get("error_message"))
        if reason == code:
            reason = next((row["reason"] for row in details if row["tool"] == tool and row["code"] == code), code)
        first = {"tool": tool, "code": code, "reason": reason}
    else:
        first = None
    return {
        "case": case, "outcome": json.loads((run_path / "outcome.json").read_text()),
        "diagnostics": json.loads((run_path / "evaluation/success_diagnostics.json").read_text()),
        "tool_failures": codes, "tool_failure_details": details, "policy_stage": stage,
        "step_source": "historical_recorder", "last_successful_action": last,
        "first_failed_action": first, "public_telemetry": replay_casting_boxes(run_path), "safety_event": None,
    }


class EpisodeAbort(BaseException):
    """Outer safety or budget stop, outside the policy's Exception handlers."""


class EpisodeGate:
    def __init__(self, adapter):
        self.adapter = adapter
        self.plant = adapter.native_env
        self.begin_tick = int(self.plant.step)
        self.limit = MAX_CONTROL_STEPS * TICKS_PER_CONTROL
        self.scoring = False
        self.stop_reason = None
        self.safety_event = None
        self.first_failed = None
        self.last_success = None
        self.failures = Counter()
        self.telemetry = None
        self.casting_boxes = {}
        self.program_error_type = None

    @property
    def ticks(self):
        return int(self.plant.step) - self.begin_tick

    @property
    def control_steps(self):
        return math.ceil(self.ticks / TICKS_PER_CONTROL)

    def safety_flags(self):
        adapter = self.adapter
        return {
            "torso_ok": adapter._peak_lifter_sum_rad <= TORSO_PITCH_MAX_RAD,
            "right_park_ok": adapter._peak_right_park_error_rad <= RIGHT_PARK_TOL_RAD,
            "contact_ok": adapter._station_contact_peak() == 0.0,
            "base_ok": adapter._base_move_mm() == 0.0 and adapter._base_yaw_delta_rad == 0.0,
        }

    def install(self):
        adapter = self.adapter
        advance = adapter._advance
        audit = adapter._audit_fixed_tick
        check_success = adapter.check_success

        def budgeted_advance(ticks):
            ceiling = self.limit if self.scoring else self.limit - SETTLE_TICKS
            if self.stop_reason == "safety_interlock" or (self.stop_reason and not self.scoring):
                raise EpisodeAbort(self.stop_reason)
            remaining = max(0, ceiling - self.ticks)
            if ticks <= remaining:
                return advance(ticks)
            if remaining:
                advance(remaining)
            self.stop_reason = "step_limit"
            raise EpisodeAbort(self.stop_reason)

        def audited_tick():
            audit()
            violated = [name for name, ok in self.safety_flags().items() if not ok]
            if violated:
                self.stop_reason = "safety_interlock"
                self.safety_event = {"control_step": self.control_steps, "violated": violated}
                raise EpisodeAbort(self.stop_reason)

        def score_with_gate():
            self.scoring = True
            try:
                if self.stop_reason == "safety_interlock":
                    return self.interrupted_score()
                try:
                    return check_success()
                except EpisodeAbort:
                    return self.interrupted_score()
            finally:
                recorder = adapter.run_observer
                if recorder is not None:
                    recorder.step_count = self.control_steps
                    if self.stop_reason == "step_limit":
                        recorder.terminal_reason = "step_limit"

        adapter._advance = budgeted_advance
        adapter._audit_fixed_tick = audited_tick
        adapter.check_success = score_with_gate

    def interrupted_score(self):
        # Report observed prefix milestones, without treating an interrupted
        # trajectory as a completed at-rest evaluation or advancing it again.
        pick, regrasp = self.adapter._lift_metrics()
        self.adapter.success_diagnostics = {
            **self.safety_flags(), "strict_score": False, "rotary": bool(self.adapter._rotary_ok),
            "spindle": None, "pick_lift_ok": pick >= PICK_LIFT_MIN_M,
            "regrasp_lift_ok": regrasp >= REGRASP_LIFT_MIN_M,
        }
        return False

    def snapshot_telemetry(self):
        adapter = self.adapter
        state = adapter.get_robot_state()
        tcp = state.end_effector_poses["primary"]
        wrench = adapter.get_wrist_wrench()
        self.telemetry = clean_telemetry({
            **self.casting_boxes,
            "tcp_position_m": [float(v) for v in tcp.position],
            "tcp_quaternion_wxyz": [float(v) for v in tcp.quaternion_wxyz],
            "force_N": wrench["force_N"], "torque_Nm": wrench["torque_Nm"],
            "jaw_stroke_opening_mm": state.gripper_positions["primary"] * 1000 * JAW_STROKE_M,
            "wrench_sample_s": wrench["t_s"],
        })

    def record_failure(self, tool, code, reason):
        self.failures[(tool, code, reason)] += 1
        if self.first_failed is None:
            self.first_failed = {"tool": tool, "code": code, "reason": reason, "control_step": self.control_steps}

    def wrap(self, name, function):
        @wraps(function)
        def call(*args, **kwargs):
            if self.stop_reason:
                raise EpisodeAbort(self.stop_reason)
            try:
                value = function(*args, **kwargs)
            except EpisodeAbort as exc:
                self.record_failure(name, str(exc), str(exc))
                raise
            except Exception:
                self.record_failure(name, "execution_failed", "execution_failed")
                raise
            if getattr(value, "ok", True) is False:
                error = getattr(value, "error", None)
                if isinstance(error, ApiError) and error.code.value in TOOL_ERRORS:
                    code = error.code.value
                    reason = safe_tool_reason(code, dict(error.details), error.message)
                    self.record_failure(name, code, reason)
                    if name == "localize_object" and reason == "casting_size_mismatch":
                        self.casting_boxes.setdefault("rejected_casting_extents_m", error.details.get("extents_m"))
                else:
                    self.record_failure(name, "execution_failed", "execution_failed")
            elif name == "localize_object":
                query = args[0] if args else kwargs.get("query")
                if isinstance(query, str) and is_casting_query(query):
                    self.casting_boxes["accepted_casting_extents_m"] = sorted(
                        value.geometry.extents.tolist(), reverse=True
                    )
            elif name in ACTION_TOOLS:
                self.last_success = {"tool": name, "control_step": self.control_steps}
            return value

        return call

    def record(self):
        return {
            "control_steps": self.control_steps, "step_source": "plant_control_periods",
            "stop_reason": self.stop_reason, "safety_event": self.safety_event,
            "last_successful_action": self.last_success, "first_failed_action": self.first_failed,
            "public_telemetry": self.telemetry, "program_error_type": self.program_error_type,
            "tool_failure_details": [
                {"tool": name, "code": code, "reason": reason, "count": count}
                for (name, code, reason), count in sorted(self.failures.items())
            ],
        }


def evaluate_child(program: Path, directory: Path, case: int) -> int:
    from cap_harness import run as runner

    if case not in CASES:
        raise ValueError("expected a packaged Dev smoke case")
    reset, register = TabletopS2Adapter.reset, CapApi.register_tools
    gates = []

    def reset_and_install(adapter, *args, **kwargs):
        result = reset(adapter, *args, **kwargs)
        gate = EpisodeGate(adapter)
        gates.append(gate)
        gate.install()
        return result

    def register_scoped(api, target):
        native = register(api, target)
        scoped = ToolRegistry(public_extension_allowlist=TABLETOP_S2_PUBLIC_TOOL_NAMES)
        for spec in native.all_specs(public_only=True):
            if spec.name not in EXCLUDED_TOOLS:
                scoped.register(gates[-1].wrap(spec.name, spec.function), name=spec.name,
                                layer=spec.layer, capability=spec.capability, public=True)
        return scoped

    class GuardedExecutor(ProgramExecutor):
        def execute_program(self, code):
            gate = gates[-1]
            try:
                result = super().execute_program(code)
            except EpisodeAbort as exc:
                error_code = ErrorCode.SAFETY_INTERLOCK if str(exc) == "safety_interlock" else ErrorCode.TRUNCATED
                result = ProgramExecutionResult(ok=False, result=None, stdout="", calls=tuple(self._calls),
                                                error=ApiError(error_code, str(exc)))
            if result.error is not None:
                gate.program_error_type = result.error.details.get("exception_type")
            gate.snapshot_telemetry()
            return result

    with (patch.object(TabletopS2Adapter, "reset", reset_and_install),
          patch.object(CapApi, "register_tools", register_scoped),
          patch.object(runner, "ProgramExecutor", GuardedExecutor)):
        outcome = runner.run_program(benchmark="tabletop_s2", suite=SUITE, task_id=case, seed=SEED,
                                     program_path=program, output_root=directory,
                                     max_steps=MAX_CONTROL_STEPS, capture_videos=False)
    atomic_record(directory / "episode-gate.json", gates[-1].record())
    return 0 if outcome.program_ok else 1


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
    except requests.RequestException as exc:
        print(json.dumps({"status": "transport_error", "error_type": type(exc).__name__}))
        return
    if not reply.ok:
        print(json.dumps({"status": "http_error", "http_status": reply.status_code}))
        return
    try:
        data = reply.json()
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        if not isinstance(content, str):
            raise TypeError("text completion expected")
    except (TypeError, KeyError, IndexError, ValueError, AttributeError) as exc:
        print(json.dumps({"status": "invalid_response", "error_type": type(exc).__name__}))
        return
    print(json.dumps({"status": "ok", "content": content, "finish": choice.get("finish_reason"),
                      "usage": data.get("usage", {})}))


def verify_model_config() -> None:
    endpoint = urlsplit(os.environ.get("LLM_BASE_URL", ""))
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname:
        raise RuntimeError("LLM_BASE_URL must be a resolved HTTP(S) endpoint")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("the configured model gateway requires OPENAI_API_KEY")


class CampaignStop(RuntimeError):
    pass


class RoundExhausted(CampaignStop):
    pass


def stop_on_signal(signum, frame):
    del frame
    raise CampaignStop(f"parent received {signal.Signals(signum).name}")


class Campaign:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.started = time.monotonic()
        self.model_calls = 0
        self.timeouts = 0
        self.model_seconds = 0.0
        self.sim_seconds = 0.0
        self.ast_passes = 0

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

    def run_child(self, cmd, *, deadline, record_path, stdin=None, stdout=None, env=None):
        record = {"status": "starting", "deadline_s": deadline, "returncode": None, "signal": None}
        atomic_record(record_path, record)
        proc = None
        clock = time.monotonic()
        try:
            proc = subprocess.Popen(
                cmd, cwd=ROOT, env=env, text=True,
                stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE if stdout is None else stdout,
                stderr=subprocess.PIPE if stdout is None else subprocess.STDOUT,
            )
            record.update(status="running", pid=proc.pid)
            atomic_record(record_path, record)
            response, _ = proc.communicate(input=stdin, timeout=deadline)
            record["status"] = "exited"
            return response, proc.returncode
        except subprocess.TimeoutExpired:
            record["status"] = "timeout"
            raise
        except BaseException:
            record["status"] = "interrupted"
            raise
        finally:
            if proc is not None:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                record.update(child_exit_status(proc))
            record["wall_s"] = round(time.monotonic() - clock, 3)
            atomic_record(record_path, record)

    def generate(
        self, version: str, history: list[dict], *, messages=None, call_cap=MAX_MODEL_CALLS,
        max_tokens=32768, reasoning_effort="medium", validate=validated_program,
    ) -> str:
        messages = messages_for(version, history) if messages is None else list(messages)
        original = list(messages)
        round_path = self.directory / version
        atomic_record(round_path / "prompt.json", messages)
        limit = min(call_cap, self.model_calls + MAX_ROUND_CALLS)
        while self.model_calls < limit:
            seconds = self.remaining(600)
            self.model_calls += 1
            call = self.model_calls
            request = {"model": MODEL, "messages": messages, "temperature": 0.2,
                       "max_tokens": max_tokens, "reasoning_effort": reasoning_effort}
            atomic_record(round_path / f"request-{call:02d}.json", request)
            self.log("model_call", call=call, version=version)
            started = time.monotonic()
            try:
                output, returncode = self.run_child(
                    [str(VENV_PY), str(DRIVER), "--model-request"], deadline=seconds,
                    stdin=json.dumps({"request": request, "timeout": seconds}),
                    record_path=round_path / f"request-{call:02d}-process.json",
                )
                if returncode:
                    response = {"status": "process_error", "returncode": returncode,
                                "signal": -returncode if returncode < 0 else None}
                else:
                    response = json.loads(output)
            except subprocess.TimeoutExpired:
                response = {"status": "timeout"}
            except (ValueError, OSError) as exc:
                response = {"status": "process_error", "error_type": type(exc).__name__}
            except BaseException:
                atomic_record(round_path / f"reply-{call:02d}.json", {"status": "interrupted"})
                raise
            finally:
                self.model_seconds += time.monotonic() - started
            atomic_record(round_path / f"reply-{call:02d}.json", response)
            self.log("model_reply", call=call, version=version, status=response["status"],
                     finish=response.get("finish"), usage=response.get("usage"))
            if response["status"] == "timeout":
                self.timeouts += 1
                if self.timeouts >= 2:
                    raise CampaignStop("two consecutive model timeouts")
                messages = original + [{"role": "user", "content":
                    "The previous request timed out before returning a program. Produce a shorter complete program."}]
                continue
            self.timeouts = 0
            if response["status"] == "process_error":
                raise CampaignStop(f"model subprocess failed on call {call}; inspect its process status")
            if response["status"] in ("transport_error", "invalid_response"):
                raise CampaignStop(f"model {response['status']} on call {call}: {response['error_type']}")
            if response["status"] != "ok":
                raise CampaignStop(f"model request failed with HTTP {response.get('http_status')}")
            try:
                if response.get("finish") == "length":
                    raise ProgramRejected("completion hit its token limit; return a shorter complete program")
                program = validate(response["content"])
                self.ast_passes += 1
                return program
            except (ValueError, SyntaxError) as exc:
                self.log("program_rejected", call=call, version=version, error=str(exc))
                messages = original + [{"role": "user", "content":
                    f"Previous source failed validation: {exc}. Fix that exact issue and return "
                    "one complete fenced Python block, without additional commentary."}]
        if self.model_calls >= call_cap:
            raise CampaignStop("model-call budget exhausted during generation")
        raise RoundExhausted(f"{version}: {MAX_ROUND_CALLS} calls without an AST-valid program")

    def episode(self, round_path: Path, program: Path, case: int) -> dict:
        seconds = self.remaining(1200)
        episode = round_path / f"case-{case:02d}"
        episode.mkdir()
        cmd = [str(VENV_PY), "-u", str(DRIVER), "--episode-worker", str(program), str(episode), str(case)]
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("OPENAI_", "LLM_")) and not key.endswith(("_API_KEY", "_TOKEN"))}
        env.update(MUJOCO_GL="egl", PYTHONDONTWRITEBYTECODE="1")
        self.log("episode_started", version=round_path.name, case=case)
        started = time.monotonic()
        try:
            with (episode / "process.log").open("w", encoding="utf-8") as stream:
                _, returncode = self.run_child(cmd, stdout=stream, deadline=seconds, env=env,
                                               record_path=episode / "process-status.json")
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
        if returncode != expected_exit or termination not in TERMINATIONS:
            raise CampaignStop(f"{round_path.name} case {case} infrastructure error")
        result_path = outcomes[0].parent
        diagnostics_path = result_path / "evaluation/success_diagnostics.json"
        gate_path = episode / "episode-gate.json"
        if not diagnostics_path.is_file() or not gate_path.is_file():
            raise CampaignStop(f"{round_path.name} case {case} missing scoring or gate diagnostics")
        gate = json.loads(gate_path.read_text())
        if gate.get("control_steps") != outcome.get("steps_executed"):
            raise CampaignStop(f"{round_path.name} case {case} disagrees on real control steps")
        _, _, stage = failure_evidence(result_path)
        codes = sorted({row["code"] for row in gate["tool_failure_details"]})
        return {"case": case, "outcome": outcome, "diagnostics": json.loads(diagnostics_path.read_text()),
                "tool_failures": codes, "policy_stage": stage, **gate,
                "path": str(result_path.relative_to(ROOT))}

    def run(self) -> int:
        history = []
        stopped = "completed"
        try:
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            self.log("campaign_started", revision=revision, suite=SUITE, seed=SEED,
                     call_cap=MAX_MODEL_CALLS, round_call_cap=MAX_ROUND_CALLS,
                     wall_cap_s=MAX_STAGE_C_SECONDS)
            for version in ("v01", "v02", "v03", "v04"):
                if self.model_calls >= MAX_MODEL_CALLS:
                    stopped = "model-call budget exhausted"
                    break
                self.remaining(600)
                directory = self.directory / version
                directory.mkdir()
                program = directory / f"{version}.py"
                calls_before, passes_before = self.model_calls, self.ast_passes
                record = {"version": version, "program": None, "records": []}
                try:
                    code = self.generate(version, history)
                except RoundExhausted as exc:
                    self.log("round_generation_exhausted", version=version, reason=str(exc))
                    record["generation_exhausted"] = True
                    history.append(record)
                    continue
                finally:
                    record["model_calls"] = self.model_calls - calls_before
                    record["ast_passes"] = self.ast_passes - passes_before
                    atomic_record(directory / "summary.json", record)
                program.write_text(code)
                self.log("program_saved", version=version)
                record["program"] = code
                history.append(record)
                for case in CASES:
                    episode = self.episode(directory, program, case)
                    record["records"].append(episode)
                    self.log("episode", version=version, **stage_row(episode))
                    atomic_record(directory / "summary.json", record)
            if any(row.get("generation_exhausted") for row in history) and stopped == "completed":
                stopped = "completed_with_generation_failures"
        except (CampaignStop, ValueError, OSError) as exc:
            stopped = str(exc)
            self.log("campaign_stop", reason=stopped)
        finally:
            result = {"status": stopped, "model": MODEL, "model_calls": self.model_calls,
                      "wall_s": round(time.monotonic() - self.started, 2),
                      "model_seconds": round(self.model_seconds, 2),
                      "simulation_seconds": round(self.sim_seconds, 2),
                      "rounds": [{"version": row["version"], "model_calls": row["model_calls"],
                                  "ast_passes": row["ast_passes"], "stages": [stage_row(r) for r in row["records"]]}
                                 for row in history]}
            atomic_record(self.directory / "final_summary.json", result)
        return 0 if stopped == "completed" else 1


def main() -> int:
    if sys.argv[1:] == ["--model-request"]:
        model_request()
        return 0
    if len(sys.argv) == 5 and sys.argv[1] == "--episode-worker":
        return evaluate_child(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
    verify_model_config()
    registry = TabletopS2TaskRegistry()
    verify_runtime(registry.root)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if revision != BASELINE or subprocess.check_output(
        ["git", "--no-optional-locks", "status", "--porcelain", "--",
         "src/cap_harness/tabletop_s2", "src/cap_harness/runtime.py", "src/cap_harness/registry.py"],
        cwd=ROOT, text=True,
    ):
        raise RuntimeError("Stage C requires the unchanged sealed S2 baseline")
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
    signal.signal(signal.SIGTERM, stop_on_signal)
    signal.signal(signal.SIGINT, stop_on_signal)
    return Campaign(directory).run()


if __name__ == "__main__":
    raise SystemExit(main())
