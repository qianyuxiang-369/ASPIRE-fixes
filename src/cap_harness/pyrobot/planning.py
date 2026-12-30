"""Opt-in, motion-free planning from explicit inputs. No scene, session or SDK client."""

from dataclasses import asdict, astuple, dataclass
import json
import operator
import os
from pathlib import Path
import subprocess

import numpy as np
from pyrobot_sdk import ArmState, Observation, Pose6D
from scipy.spatial.transform import Rotation

from cap_harness.environments import repository_root


@dataclass(frozen=True)
class PathPlan:
    ok: bool
    candidate: int | None
    poses: list[Pose6D]
    waypoints: list[list[float]]
    segments: list[list[list[float]]]
    diagnostics: dict


def axial_grasps(centers, axis, tcp_to_center, *, samples=72, standoff=None):
    """Sample parallel side grasps around any axis, with both signs, for caller-supplied
    1–256 grip centers in base_link (N,3), 1–180 angular samples per sign.
    Local tool X lies along axis, Y points into the grasp.
    tcp_to_center is the calibrated local XYZ offset (m). Optional standoff lists one
    distance per center, subtracting it along local Y. Returns (2*samples,N,7) alternative
    constant-orientation TCP paths, XYZ metres + quaternion XYZW. For rotationally
    interchangeable grasps plan_paths can also search changing azimuth (swivel=True).
    No filtering or motion.
    """
    c = np.atleast_2d(np.asarray(centers, dtype=float))
    x = np.asarray(axis, dtype=float)
    if not 1 <= samples <= 180 or not 1 <= len(c) <= 256 or c.shape != (len(c), 3):
        raise ValueError("Expected 1–256 centers of length 3 and 1–180 angular samples")
    if x.shape != (3,) or not np.linalg.norm(x) > 0:
        raise ValueError("Expected a nonzero XYZ axis")
    x = x / np.linalg.norm(x)
    y = np.cross(x, np.eye(3)[np.argmin(np.abs(x))])
    y /= np.linalg.norm(y)
    angles = np.arange(samples)[:, None] * (2 * np.pi / samples)
    approaches = np.cos(angles) * y + np.sin(angles) * np.cross(x, y)
    a = np.repeat([x, -x], samples, axis=0)
    b = np.tile(approaches, (2, 1))
    rot = np.stack([a, b, np.cross(a, b)], axis=-1)
    pos = c[None] - (rot @ np.asarray(tcp_to_center, dtype=float))[:, None]
    if standoff is not None:
        distances = np.asarray(standoff, dtype=float)
        if distances.size != len(c):
            raise ValueError(f"standoff needs one distance per center ({len(c)} in total)")
        pos -= b[:, None] * distances.reshape(len(c), 1)
    quat = Rotation.from_matrix(rot).as_quat()
    return np.concatenate([pos, np.repeat(quat[:, None], len(c), axis=1)], axis=-1)


def plan_paths(
    state: ArmState,
    paths,
    arm: str,
    *,
    boxes=(),
    segment_boxes=None,
    free_segments=(),
    swivel=False,
    joint_margin_rad=0.0,
) -> PathPlan:
    """Offline G1 fixed-torso IK for your absolute TCP paths from a measured ArmState.
    Accepts (alternatives,N,7) or (N,7) XYZ+XYZW in base_link metres, or one
    sequence of SDK Pose6D targets such as PathPlan.poses (1–8192 poses total).
    Checks the whole
    waypoint sequence, ranks by joint continuity. Samples the arm and open hand
    against themselves, nominal torso/head and caller-supplied obstacle boxes
    [xmin,ymin,zmin,xmax,ymax,zmax]. boxes applies throughout. Optional segment_boxes
    maps zero-based segment indices to additional lists of boxes on that segment only.
    joint_margin_rad optionally insets each active joint range, including at the start.
    Includes coarse chassis bounds. No environment checks without boxes.
    Excludes the other arm and payload.
    No guarantee. No motion. For axially symmetric grasps only, swivel=True allows
    different candidate indices per waypoint while preserving tool X orientation.
    If .ok, .candidate indexes the initial choice, .poses are the selected SDK Pose6Ds and
    .waypoints their corresponding joint_reference lists in radians. free_segments lists
    zero-based segments where a detour is allowed (segment i ends at pose i). Follow
    .segments[i] via move_joint_trajectory in that case, including every intermediate
    waypoint. Joint interpolation is not straight TCP travel. See .diagnostics for failures.
    """
    return _plan(state, paths, arm, boxes, segment_boxes, free_segments, swivel, joint_margin_rad)


def _targets(paths):
    if isinstance(paths, (list, tuple)) and paths and isinstance(paths[0], Pose6D):
        paths = [astuple(p) for p in paths]
    return np.asarray(paths, dtype=float)


def _plan(
    state, paths, arm, boxes, segment_boxes, free_segments, swivel, joint_margin_rad, **params
):
    paths = _targets(paths)
    if paths.ndim == 2:
        paths = paths[None]
    if paths.ndim != 3 or paths.shape[2] != 7 or not 1 <= paths.size // 7 <= 8192:
        raise ValueError("Supply 1–8192 total poses as XYZ + XYZW")
    extras = {operator.index(k): _boxes(v) for k, v in (segment_boxes or {}).items()}
    free = list(map(operator.index, free_segments))
    if any(i not in range(paths.shape[1]) for i in [*extras, *free]):
        raise ValueError("Segment index outside path")
    result = _request(
        state,
        arm,
        boxes,
        paths=paths.tolist(),
        segment_boxes=extras,
        free_segments=free,
        swivel=swivel,
        joint_margin_rad=float(joint_margin_rad),
        **params,
    )
    index = result["candidate"]
    indices = result["diagnostics"].get("indices", [index] * paths.shape[1])
    poses = (
        []
        if index is None
        else [Pose6D(*p) for p in paths[indices, np.arange(len(indices))].tolist()]
    )
    return PathPlan(ok=index is not None, poses=poses, **result)


def plan_view(
    state: ArmState,
    wrist: Observation,
    points,
    arm: str,
    *,
    normal=None,
    boxes=(),
    joint_margin_rad=0.0,
) -> PathPlan:
    """Plan a new wrist viewpoint, no motion. Use state and matching wrist capture at the
    same posture. Aim at 1–16 base_link XYZ points in metres or a measured Surface
    (aims at the endpoints of its uncertain edges). Optional outward normal favors a front-on
    view. Same boxes, joint_margin_rad and limitations as plan_paths. If .ok,
    .segments[0] is a joint route (may include a detour) to .poses[0]. Field of view
    predictions screen robot and box occlusion. Points inside boxes are occluded.
    Verify using a fresh observation.
    """
    from .vision import Surface

    if wrist.camera != arm + "_wrist" or wrist.intrinsics is None or wrist.camera_pose is None:
        raise ValueError("Need calibrated wrist observation for the selected arm")
    if isinstance(points, Surface):
        surface = points
        # The center can be occupied even when the missing edge is visible.
        bounds = {"min": surface.minimum, "max": surface.maximum}
        points = [
            [x[0], y[1], surface.center[2]]
            for i, x in bounds.items()
            for j, y in bounds.items()
            if "x" + i in surface.uncertain or "y" + j in surface.uncertain
        ] or [surface.center]
        if normal is None:
            normal = [0.0, 0.0, 1.0]
    xyz = np.atleast_2d(np.asarray(points, dtype=float))
    if xyz.shape != (len(xyz), 3) or not 1 <= len(xyz) <= 16:
        raise ValueError("Need 1–16 XYZ points")
    if normal is not None:
        n = np.asarray(normal, dtype=float)
        if n.shape != (3,) or not np.linalg.norm(n) > 0:
            raise ValueError("Need a nonzero XYZ normal")
        normal = n.tolist()
    camera = dict(camera_pose=asdict(wrist.camera_pose), intrinsics=asdict(wrist.intrinsics))
    response = _request(
        state,
        arm,
        boxes,
        camera=camera,
        points=xyz.tolist(),
        normal=normal,
        joint_margin_rad=float(joint_margin_rad),
    )
    pose = response.pop("pose")
    return PathPlan(ok=pose is not None, poses=[Pose6D(*pose)] if pose else [], **response)


def _boxes(boxes):
    bounds = np.asarray(boxes, dtype=float).reshape(-1, 6)
    if np.any(bounds[:, :3] >= bounds[:, 3:]):
        raise ValueError("Expected boxes with XYZ min below max")
    return bounds.tolist()


def _request(state, arm, boxes, **params):
    if arm not in ("left", "right") or not isinstance(state, ArmState):
        raise ValueError("Provide get_state data for a single arm and the matching side")
    bounds = _boxes(boxes)
    if len(bounds) + sum(map(len, params.get("segment_boxes", {}).values())) > 64:
        raise ValueError("Supply at most 64 obstacle boxes in total")
    return _compute(dict(state=asdict(state), arm=arm, boxes=bounds, **params))


def check_context(states, **measurements):
    """Offline deployment check only. No planning, motion or session."""
    return _compute({"states": states, **measurements})


def _compute(request):
    root = repository_root()
    repos = Path(os.getenv("PYROBOT_REPOS", root / ".venv-pyrobot/repos")).resolve()
    proc = subprocess.run(
        [
            root / ".venv-pyrobot-mujoco/bin/python",
            "-IB",
            root / "experiments/pyrobot/plan.py",
            repos,
        ],
        input=json.dumps(request, allow_nan=False),
        capture_output=True,
        text=True,
        timeout=90,
    )
    if proc.returncode:
        raise ValueError(proc.stderr.strip().split("\n")[-1] or f"Planner exited {proc.returncode}")
    return json.loads(proc.stdout)
