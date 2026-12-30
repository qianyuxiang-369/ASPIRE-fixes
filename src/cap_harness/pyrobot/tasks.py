"""Public G1-swap task contracts. Order is the persisted benchmark task ID."""

import json
import sys

from cap_harness.contracts import TaskContext
from cap_harness.environments import repository_root

HORIZON = 150_000  # 300 seconds at the scene's 2 ms timestep.
# Public fixture calibration absent from RobotCapabilities, also used for palm slip.
HAND_PROFILE = repository_root() / "scripts/pyrobot_swap/hand.json"
HAND = json.loads(HAND_PROFILE.read_bytes())
_MOTION = (
    "Use the left hand only. Keep the right arm stationary and avoid cabinet contact."
    " Each moved can must be lifted at least 120 mm with opposing finger contacts."
    " Finish with the hand open and clear, both cans upright within 5 degrees and stable"
    " on the cabinet for one second within 10 mm of their goals."
)
_STILL = "Keep the black can within 10 mm of its initial position throughout. "
_CATALOG = {
    "locate": (
        "Locate both can centers from camera observations without motion.",
        "Return red and black as XYZ lists in base_link metres, each within 10 mm.",
    ),
    "lift": ("Lift the red can and return it to its initial position.", _STILL + _MOTION),
    "transfer": (
        "Move the red can to the cabinet top center offset by 190 mm along base_link +Y.",
        _STILL + _MOTION,
    ),
    "swap": ("Exchange the initial locations of the red and black cans.", _MOTION),
}
TASKS = tuple(_CATALOG)


def calibration(hand):
    return (
        f"Tool calibration: palm center {tuple(hand['palm_center_m'])} m in {hand['link']}. "
        f"{hand['axes']} {hand['actuation']}"
    )


# Canonical single-line contracts remain valid as input to the CLI and old campaigns.
GOALS = {
    name: " ".join(parts) + (" " + calibration(HAND) if name != "locate" else "")
    for name, parts in _CATALOG.items()
}


def get_task_context(name, goal=None):
    tid = TASKS.index(name)
    instruction, criteria = _CATALOG[name]
    public = dict(instruction=instruction, criteria=criteria, episode_max_steps=HORIZON)
    if name != "locate":
        public["tool"] = HAND
    return TaskContext(
        suite="g1_swap",
        task_id=tid,
        task_name=name,
        family="pyrobot-sim",
        language=instruction if goal in (None, name) else goal,
        metadata=public,
    )


def task_spec(name, goal=None):
    ctx = get_task_context(name, goal)
    return dict(
        benchmark=ctx.family,
        suite=ctx.suite,
        task_id=ctx.task_id,
        task_name=ctx.task_name,
        language=ctx.language,
        metadata=dict(ctx.metadata),
    )


def assignment(task):
    """Render only public fields. Preserve the user's own text and campaign identity."""
    goal = task.get("language") or task.get("task_name")
    if not goal:
        return ""
    text = f"\nTask goal\n\n{goal}\n"
    public = task.get("metadata")
    if not public or goal == GOALS.get(task.get("task_name")):
        return text
    if public["instruction"] != goal:
        text += "\nMatched benchmark objective\n" + public["instruction"] + "\n"
    text += "\nPublic task contract\n" + public["criteria"] + "\n"
    if tool := public.get("tool"):
        text += "\n" + calibration(tool) + "\n"
    return text


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "names", nargs="*", help="task keys to export, defaults to the full catalog"
    )
    args = parser.parse_args()
    if unknown := set(args.names).difference(TASKS):
        parser.error(f"unknown tasks {sorted(unknown)}, choose from {TASKS}")
    json.dump([task_spec(k) for k in dict.fromkeys(args.names or TASKS)], sys.stdout, indent=2)
