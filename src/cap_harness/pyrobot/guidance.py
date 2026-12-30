"""Author-facing guidance. Independent from SDK permissions and policy capabilities."""

import os

from .extensions import GROUPS, features


def guidance():
    """Explicit ablations for experiments. Ordinary authors receive both."""
    level = os.environ.get("ASPIRE_PYROBOT_GUIDANCE", "full")
    if level not in ("full", "tools", "practice"):
        raise ValueError("ASPIRE_PYROBOT_GUIDANCE must be full, tools or practice")
    return {"tool_guide": level != "practice", "practice": level != "tools"}


def experience(skill, config=None):
    """Import reviewed portable excerpts, never benchmark recipes or example programs."""
    parts = ["Shared Fix Loop skills. Treat advice as hypotheses, subject to this SDK."]

    def excerpt(name, start, stop="\n\n"):
        source = (skill / "skills" / (name + ".md")).read_text() + "\n\n"
        begin = source.index(start)
        text = source[begin : source.index(stop, begin)].strip()
        parts.append(f"{name}.md · {text}")

    excerpt("task-exploration", "This analysis comes from one scene")
    excerpt("localize", "When a scene contains two visually similar", ":\n")
    excerpt("localize", "A mask's projected Z")
    excerpt("grasp", "**Never infer grasp success", " —")
    excerpt("transport", "After releasing a grasped object")
    excerpt("manipulation", "**Guard every motion**", " —")

    native = (skill / "subagent-prompt.md").read_text()
    start = native.index("- Debugging may tune generic relative offsets")
    parts.append(native[start : native.index("\n- Before writing", start)])
    # Retain the native diagnosis table while translating evidence to this tool surface.
    table = native[native.index("| Mode | Evidence | Typical fix |") :].split("\n\n", 1)[0]
    parts.append(
        table.replace("Failed `solve_ik`/`plan_motion` span", "IK or path failure").replace(
            "`task_success=false`", "the task fails"
        )
    )
    parts.append((skill / "pyrobot-practice.md").read_text().strip())
    text = "\n\n".join(parts)
    if not features(config)["vision"]:
        text = text.replace(" from `segment_text()`", "")
    return text


# The keys are capability groups, not a second registry of available functions.
# Signatures, records and usage constraints come from the enabled runtime itself.
GUIDE = {
    "vision": (
        "SAM3 GPU masks on RGB. Local reprojection and visible geometry.",
        "Mask confidence does not establish identity, depth or object center. Empty masks can "
        "reflect viewpoint, ambiguity or provider failure. Text and original-pixel point prompts "
        "are alternatives. Use the matching calibrated depth frame for 3D. Invalid depth "
        "and surface clipping limit the estimate. Native geometry Pose uses WXYZ.",
    ),
    "planning": (
        "Cheap axial grasp sampling. CPU path or wrist-view IK with explicit boxes.",
        "Analytical candidates assume a suitable axis and tool offset. They cost no inference "
        "and do not check contact. Provide 1–8192 TCP poses in total. Inspect diagnostics for "
        "failed segments and reach. IK failure is conditional on the seed, orientation and limits. "
        "Default target interpolation alone does not check the swept environment.",
    ),
    "grasps": (
        "Contact-GraspNet GPU proposals from point clouds. Local mapping to tool paths.",
        "Useful without an assumed object axis. Thin, occluded or noisy surfaces can give no "
        "usable contacts. Check the error before interpreting an empty result. Remeasure or "
        "consider geometric candidates. Parallel-gripper contacts require a calibrated tool "
        "mapping. Scores do not certify finger fit, reach or retention.",
    ),
    "scene": (
        "Fuse static views, assess visibility, model obstacles or payload and check paths on CPU.",
        "Use common base_link metres, measured bounds and consistent timestamps. Unknown space "
        "is not clear. Exclude stale observations after movement. Attachment moves one obstacle "
        "into the swept payload model and assumes rigid retention. After release update the "
        "world and remove the attachment. Omitting a volume leaves it unchecked.",
    ),
    "curobo": (
        "cuRobo GPU detours on measured scenes. Limited search per call.",
        "Higher cost than interpolation. Diagnose IK, collision rejection, timeout and truncation "
        "separately. Search exhaustion is inconclusive. A plan is conditional on modeled bodies "
        "and fixed attachment. Executing only endpoints can follow a different path.",
    ),
}


def directory(api):
    """A compact index. describe reads the same full contract, scoped to one name."""
    view = dict(api)
    for key in GROUPS:
        if key in api:
            section = api[key]
            view[key] = dict(use=GUIDE[key][0], functions=list(section["functions"]))
    view["methods"] = {k: doc.partition("  ")[0] for k, doc in api["methods"].items()}
    view["help"] = (
        "Use describe(name) for full details by function or group. SDK methods use pyrobot., "
        "other functions are bare names. Only listed calls are available. Planner functions "
        "do not move the robot. Check dependencies, return fields and limits before use."
    )
    return view


def describe(api, name):
    sdk = name.removeprefix("pyrobot.")
    if sdk in api["methods"] or name == "sdk":
        return dict(
            methods={sdk: api["methods"][sdk]} if sdk in api["methods"] else api["methods"],
            records=api["record_types"],
            motion=api["motion"],
            result="Check Result.success, .error and nullable .data. "
            "A command result does not verify object state. Reads consume no motion time.",
        )
    for key in GROUPS:
        if key not in api:
            continue
        section = api[key]
        functions = section["functions"]
        if name == key or name in functions:
            return dict(
                group=key,
                functions=functions if name == key else {name: functions[name]},
                records=section["records"],
                limits=GUIDE[key][1],
                units="base_link metres, radians, seconds. SDK Pose6D and path rows use XYZW.",
            )
    groups = ", ".join(k for k in GROUPS if k in api)
    raise ValueError(
        "Choose sdk, an enabled algorithm group or an exact function from observe. "
        f"Enabled groups: {groups or 'none'}. Use observe('task') for the task contract."
    )
