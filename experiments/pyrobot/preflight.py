"""Offline, single-arm IK preflight with the local rosbridge simple solver."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np


def solver(profile, *, base_frame="base_link", **settings):
    from kinematic_solver.service import build_service

    return build_service(
        profile_path=profile,
        urdf_path=None,
        backend_name="simple",
        base_frame=base_frame,
        tcp_links=json.loads(profile.read_text())["ee_links"],
        **settings,
    )


def wrist_envelope(service, arm, joints, target):
    """Necessary reach bounds for a 7R chain. Never use these as a feasibility test."""
    from kinematic_solver.model import _axis_angle
    from scipy.spatial.transform import Rotation

    model = service.model
    names, chain = model.arm_joints[arm], model.chains[arm]
    start = next(i for i, joint in enumerate(chain) if joint.name == names[0])
    links = chain[start : start + len(names)]
    tail = chain[start + len(names) :]
    if (
        len(names) != 7
        or [j.name for j in links] != list(names)
        or any(j.kind != "revolute" for j in links)
        or any(j.kind != "fixed" for j in tail)
    ):
        return {}
    # Shoulder origin in the same base frame as the commanded TCP.
    frame = np.eye(4)
    for joint in chain[:start]:
        frame = frame @ joint.origin
        if joint.kind in ("revolute", "continuous"):
            frame[:3, :3] = frame[:3, :3] @ _axis_angle(joint.axis, joints[joint.name])
        elif joint.kind == "prismatic":
            frame[:3, 3] += frame[:3, :3] @ joint.axis * joints[joint.name]
    shoulder = (frame @ links[0].origin)[:3, 3]
    upper, elbow, forearm, last = links[2], links[3], links[4], links[6]
    norm = np.linalg.norm
    a, b = (norm(j.origin[:3, 3]) for j in (upper, forearm))
    if not (a and b) or None in (elbow.lower, elbow.upper):
        return {}
    # Bound departures from two collinear links at zero elbow angle. Rotation about
    # joint 3 leaves its axis invariant. Joint 4 can bend it by at most |q4|.
    axis = upper.axis / norm(upper.axis)
    u = upper.origin[:3, :3].T @ upper.origin[:3, 3]
    if u @ axis < 0:
        axis = -axis
    v = elbow.origin[:3, :3] @ forearm.origin[:3, 3]
    bend = min(math.pi, max(abs(elbow.lower), abs(elbow.upper)))
    inner = math.sqrt(max(0, a * a + b * b + 2 * a * b * math.cos(bend)))
    inner -= norm(u - a * axis) + norm(v - b * axis)

    # Project the final translation onto the last axis. Carry any eccentricity,
    # intermediate offsets and both official FK tolerances as uncertainty.
    tool = np.eye(4)
    for joint in tail:
        tool = tool @ joint.origin
    offset = last.origin[:3, :3].T @ last.origin[:3, 3]
    z = last.axis / norm(last.axis)
    axial = z * (offset @ z)
    wrist_to_tcp = tool[:3, :3].T @ (axial + tool[:3, 3])
    error = norm(offset - axial) + sum(norm(j.origin[:3, 3]) for j in links[1::2])
    error += service.position_tolerance_m
    delta = target["xyz"] - shoulder
    direction = Rotation.from_quat(target["quat"]).apply(wrist_to_tcp)
    distance = norm(delta - direction)
    lo, hi = inner - error, a + b + error
    # Only radial motion matters here. Use the law of cosines at the extremes of
    # the allowed orientation cone, keeping the full translation error on each side.
    d, length = norm(delta), norm(direction)
    if d and length:
        angle = math.acos(np.clip(delta @ direction / (d * length), -1, 1))
        tol = service.orientation_tolerance_rad

        def radius(theta):
            return math.hypot(d - length * math.cos(theta), length * math.sin(theta))

        lo -= radius(min(math.pi, angle + tol)) - distance
        hi += distance - radius(max(0, angle - tol))
    lo = max(0, lo)
    tcp_bound = (
        sum(norm(j.origin[:3, 3]) for j in chain[start + 1 :]) + service.position_tolerance_m
    )
    reason = None
    if d > tcp_bound:
        reason = "tcp_position_beyond_reach"
    elif distance > hi:
        reason = "wrist_beyond_reach"
    elif distance < lo:
        reason = "wrist_inside_elbow_limit"
    return dict(
        reason=reason,
        shoulder_to_wrist_m=distance,
        necessary_interval_m=[lo, hi],
        tcp_to_wrist_local_m=(-wrist_to_tcp).tolist(),
        elbow_joint=elbow.name,
    )


def explain_rejection(service, arm, joints, target):
    """Look for a numerical witness offline. Never replace a command or report a joint solution."""
    from kinematic_solver.service import RequestError

    evidence = wrist_envelope(service, arm, joints, target)
    if evidence.get("reason"):
        return evidence
    evidence["reason"] = "unresolved"
    names = service.model.arm_joints[arm]
    limits = np.array([service.model.limits(n) for n in names], dtype=float)
    if not np.isfinite(limits).all():
        return evidence
    rng = np.random.default_rng(12729)
    for guess in rng.uniform(*limits.T, size=(24, len(names))):
        seed = {**joints, **dict(zip(names, guess))}
        solution = service.backend.ik(arm, target, seed)["joints"]
        try:
            service._validate_joints({**seed, **solution}, [arm])
            service._validate_solution(arm, target, seed, solution)
        except RequestError:
            continue
        evidence["reason"] = "other_numerical_seed_passed_fk"
        break
    return evidence


def check_path(service, arm, joints, targets, *, diagnostics=False):
    """Check absolute SDK poses in order. A rejected candidate never seeds the next IK."""
    from kinematic_solver.service import RequestError, _pose

    q = service._validate_joints(joints, [arm])
    steps = []
    for index, pose in enumerate(targets):
        target = _pose(
            {"xyz": [pose[k] for k in "xyz"], "quat": [pose["q" + k] for k in "xyzw"]},
            f"targets[{index}]",
        )
        candidate = service.backend.ik(arm, target, q)["joints"]
        try:
            result = service._validate_solution(arm, target, q, candidate)
        except RequestError as error:
            if error.code != "unreachable":
                raise
            step = dict(error.details)
            if diagnostics:
                step["diagnosis"] = explain_rejection(service, arm, q, target)
            steps.append(step)
            return {"status": "unreachable", "first_rejection": index, "steps": steps}
        step = dict(result["diagnostics"])
        if diagnostics:
            step["max_joint_change_rad"] = max(abs(candidate[k] - q[k]) for k in candidate)
        else:
            step["joints"] = candidate
        steps.append(step)
        q.update(candidate)
    return {"status": "passed" if steps else "empty", "first_rejection": None, "steps": steps}


def nominal_context(service, arm, state):
    """Check measured TCP against the same fixed-joint model used by path planning."""
    from kinematic_solver.model import pose_error

    q = dict.fromkeys(service.model.required_for(arm), 0.0)
    q.update(zip(service.model.arm_joints[arm], state["joint_positions"], strict=True))
    p = state["ee_pose"]
    measured = dict(xyz=[p[k] for k in "xyz"], quat=[p["q" + k] for k in "xyzw"])
    distance, angle = pose_error(service.backend.fk(arm, q), measured)
    return q, dict(
        position_error_m=distance,
        orientation_error_rad=angle,
        matches_planner=distance <= 0.0005 and angle <= 0.001,
    )


def observed_path(service, arm, state, targets):
    """The diagnostic query uses the official solver's own acceptance tolerances."""
    q, context = nominal_context(service, arm, state)
    if (
        context["position_error_m"] > service.position_tolerance_m
        or context["orientation_error_rad"] > service.orientation_tolerance_rad
    ):
        raise ValueError("Observed TCP does not match nominal fixed joints. Need more state.")
    return check_path(service, arm, q, targets, diagnostics=True)


def trajectory_metrics(model, arm, times, positions):
    """Evaluate recorded samples in profile arm order, using URDF limits."""
    from xml.etree import ElementTree as ET

    t, q = np.asarray(times, dtype=float), np.asarray(positions, dtype=float)
    names = model.arm_joints[arm]
    if t.ndim != 1 or len(t) < 2 or q.shape != (len(t), len(names)):
        raise ValueError("expected at least two samples in profile joint order")
    if not (np.isfinite(t).all() and np.isfinite(q).all() and (np.diff(t) > 0).all()):
        raise ValueError("expected finite samples with increasing timestamps")
    urdf = ET.parse(model.urdf_path)
    limits = [urdf.find(f'joint[@name="{name}"]/limit') for name in names]
    velocity = np.array([float(limit.attrib["velocity"]) for limit in limits])
    lo, hi = np.array([model.limits(name) for name in names], dtype=float).T
    if not (np.isfinite([lo, hi, velocity]).all() and (velocity > 0).all()):
        raise ValueError("expected bounded joints and positive URDF velocity limits")
    margin = np.minimum(q - lo, hi - q)
    ratio = np.abs(np.diff(q, axis=0) / np.diff(t)[:, None]) / velocity
    i, j = np.unravel_index(margin.argmin(), margin.shape)
    return {
        "min_margin": float(margin[i, j]),
        "joint": names[j],
        "at_s": float(t[i]),
        "max_speed_ratio": float(ratio.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--base-frame", default="base_link")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--damping", type=float)
    args = parser.parse_args()
    settings = {
        k: v for k, v in vars(args).items() if k in ("iterations", "damping") and v is not None
    }
    service = solver(args.profile, base_frame=args.base_frame, **settings)
    if str(args.plan) == "-":
        print(json.dumps(observed_path(service, **json.load(sys.stdin)), allow_nan=False))
        return 0
    report = check_path(service, **json.loads(args.plan.read_text()))
    report.update(
        model=service.info(), iterations=service.backend.iterations, damping=service.backend.damping
    )
    print(json.dumps(report, allow_nan=False))
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
