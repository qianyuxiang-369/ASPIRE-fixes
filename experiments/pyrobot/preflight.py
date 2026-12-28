"""Offline, single-arm IK preflight with the local rosbridge simple solver."""

import argparse
import json
from pathlib import Path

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


def check_path(service, arm, joints, targets):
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
            steps.append(error.details)
            return {"status": "unreachable", "first_rejection": index, "steps": steps}
        steps.append({"joints": candidate, **result["diagnostics"]})
        q.update(candidate)
    return {"status": "passed" if steps else "empty", "first_rejection": None, "steps": steps}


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
    report = check_path(service, **json.loads(args.plan.read_text()))
    report.update(
        model=service.info(), iterations=service.backend.iterations, damping=service.backend.damping
    )
    print(json.dumps(report, allow_nan=False))
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
