"""Generate Tabletop S2 policies using a caller-provided language model."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from cap_harness.api import CapApi
from cap_harness.registry import TABLETOP_S2_PUBLIC_TOOL_NAMES, ToolRegistry

from .adapter import TabletopS2Adapter
from .registry import TASK_LANGUAGE

if TYPE_CHECKING:
    from cap_harness.run import RunOutcome


def policy_prompt() -> str:
    """Build the model input from public tool metadata without resetting an episode."""
    api = CapApi(TabletopS2Adapter(), home_joint_positions={"primary": np.zeros(7)})
    registry = api.register_tools(
        ToolRegistry(public_extension_allowlist=TABLETOP_S2_PUBLIC_TOOL_NAMES)
    )
    tools = [
        f"{spec.documented_signature}\n    {spec.docstring}"
        for spec in registry.all_specs(public_only=True)
        if spec.name.startswith("tabletop_s2.")
        or spec.name
        in {
            "get_task_context",
            "get_robot_state",
            "get_observation",
            "close_gripper",
        }
    ]
    return f"""Write a single ASPIRE Python program for a simulated fixed-base Cruzr S2.
Goal: {TASK_LANGUAGE}
Return only Python. The environment injects the functions listed below and Pose.
The only permitted import is math. Use the same policy on every layout and seed.
Do not use case IDs, scoring information, simulator state or file access.
Assign result to a dictionary with ok, stage and reason. Bound recovery attempts.
Keep the base fixed, the right arm parked and the torso within 30 degrees.
Stay within get_task_context().metadata["episode_steps_remaining"].
Use observed casting and fixture poses in base_link. Plan transfers with a payload_pose
computed from get_robot_state().end_effector_poses["primary"] and tcp_from_part.
Pose fields are position, quaternion_wxyz and frame. Read .ok on motion results,
["ok"] on tool dictionaries. Casting estimation returns pose, refined and table_z_m.
Fixture estimation returns pose. Candidate selection returns best, a plan with
tcp_from_disk (in frame tcp) and targets pregrasp, hover, grasp, breakaway, lift.
Placement and insertion targets include transfer and above_pins. Use clearance
checks except at intentional grasp and breakaway. A successful desk plan contains
first and placement. Derive the desk target part pose from seat TCP and tcp_from_disk.
Tare the open jaws at hover. Confirm jaw stroke, then weight after lifting at least
100 mm. Refit the in-hand pose. Use a desk turn only after direct planning fails.
Reobserve after any release. Require seated, part_pose and branch before regrasping.
The visual servo returns converged, fixture_pose and tcp_from_part.
Regrasp and lift at least 75 mm, then insert on the spindle using B1.
Never command another insertion on uncertain post-release vision. On a blocked
force action keep the gripper closed. Verify the final released casting visually.
The force tools perform their own guarded releases. Check both ok and released.
Public tool contracts follow.
""" + "\n".join(tools)


def generate_policy(generate: Callable[[str], str], directory: Path) -> Path:
    """Save one agent response for evaluation through the normal ProgramExecutor."""
    prompt = policy_prompt()
    source = generate(prompt)
    if not isinstance(source, str) or not source.strip():
        raise ValueError("expected Python source from policy generator")
    # Only the harness may execute the response, after validating its syntax and tools.
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "program.py"
    path.write_text(source, encoding="utf-8")
    (directory / "prompt.txt").write_text(prompt, encoding="utf-8")
    (directory / "generation.json").write_text(
        json.dumps(
            {
                "policy_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    return path


def evaluate_generated_policy(
    generate: Callable[[str], str], directory: Path, *, task_id: int, seed: int = 0
) -> RunOutcome:
    """Run one generated program in the simulated benchmark and record the model turn."""
    from cap_harness.run import run_program

    program = generate_policy(generate, directory)
    trace = directory / "turns.jsonl"
    trace.write_text(
        json.dumps(
            {
                "prompt": (directory / "prompt.txt").read_text(encoding="utf-8"),
                "response": program.read_text(encoding="utf-8"),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return run_program(
        benchmark="tabletop_s2",
        suite="fixed_robot_v7_12",
        task_id=task_id,
        seed=seed,
        program_path=program,
        output_root=directory / "evaluation",
        model_trace=trace,
        flat_layout=True,
        capture_videos=False,
    )


if __name__ == "__main__":
    print(policy_prompt())
