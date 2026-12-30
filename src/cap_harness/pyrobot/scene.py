"""Explicit, observation-only planning snapshots. No implicit capture or simulator access."""

from dataclasses import asdict, dataclass

import numpy as np
from pyrobot_sdk import ArmState, Observation, Pose6D

from cap_harness import geometry
from cap_harness.contracts import PointCloud

from .planning import PathPlan, _plan, _targets
from .vision import Surface, _depth_cloud, calibrated, sdk_pose


def fuse_clouds(views, *, voxel_size_m=0.005) -> PointCloud:
    """Combine calibrated SDK observations or base_link PointClouds of a STATIC scene
    or the same segmented object. Use mask_to_point_cloud on each matching frame
    first for objects. Keeps one measured sample per voxel, including RGB when available.
    No object tracking, occlusion completion or removal of moving robot parts.
    """
    clouds = [_depth_cloud(v)[0] if isinstance(v, Observation) else v for v in views]
    if not clouds or any(c.frame != "base_link" for c in clouds):
        raise ValueError("Need nonempty calibrated views in base_link")
    if not np.isfinite(voxel_size_m) or voxel_size_m <= 0:
        raise ValueError("voxel_size_m must be positive")
    points = np.concatenate([c.points for c in clouds])
    # Same first-sample convention as CapApi._planning_scene.
    cells = np.floor(points / voxel_size_m).astype(np.int64)
    keep = np.sort(np.unique(cells, axis=0, return_index=True)[1])
    colors = None
    if all(c.colors is not None for c in clouds):
        colors = np.concatenate([c.colors for c in clouds])[keep]
    return PointCloud(points[keep], "base_link", colors)


def depth_visibility(observations, points, *, tolerance_m=0.003):
    """Classify base_link XYZ points across calibrated static views. Returns one label
    per point: surface, free (in front of a return), unknown (including occlusion),
    or conflict (different views supply incompatible evidence). Point samples only.
    """
    xyz = np.atleast_2d(points)
    if not np.isfinite(tolerance_m) or tolerance_m < 0:
        raise ValueError("Use a nonnegative depth tolerance")
    seen = np.zeros(len(xyz), dtype=bool)
    free = np.zeros(len(xyz), dtype=bool)
    for obs in observations:
        cam = calibrated(obs)
        p = geometry.transform_points(xyz, geometry.invert_transform(cam.camera_pose.as_matrix()))
        i = np.flatnonzero(p[:, 2] > 0)
        uvz = p[i] @ cam.intrinsics.T
        uv = np.rint(uvz[:, :2] / uvz[:, 2:])
        valid = np.all((uv >= 0) & (uv < cam.depth_m.shape[::-1]), axis=1)
        i = i[valid]
        u, v = uv[valid].astype(int).T
        depth = cam.depth_m[v, u]
        dz = depth - p[i, 2]
        seen[i] |= (depth > 0) & (np.abs(dz) <= tolerance_m)
        free[i] |= dz > tolerance_m
    return np.select([seen & free, seen, free], ["conflict", "surface", "free"], "unknown").tolist()


@dataclass(frozen=True)
class Obstacle:
    bounds: list[float]
    uncertain: list[str]


def obstacle(source, *, bottom=None, padding=0.0, max_size=None) -> Obstacle:
    """One base_link box in metres from a Surface (supply bottom Z), PointCloud
    or measured [xmin,ymin,zmin,xmax,ymax,zmax]. Never shrinks visible extents.
    .uncertain lists unbounded faces, including hidden sides of a partial cloud.
    Optional known upper bounds max_size=[dx,dy,dz] enclose all compatible boxes.
    Padding is per side and does not resolve uncertainty.
    """
    if isinstance(source, Surface):
        lo, hi = source.minimum.copy(), source.maximum.copy()
        unknown = list(source.uncertain)
    elif isinstance(source, PointCloud):
        if source.frame != "base_link":
            raise ValueError("Object cloud must be in base_link")
        lo, hi = source.points.min(axis=0), source.points.max(axis=0)
        unknown = [a + end for a in "xyz" for end in ("min", "max")]
    else:
        lo, hi = np.array(source, dtype=float).reshape(2, 3)
        unknown = []
    if bottom is not None:
        if bottom > lo[2]:
            raise ValueError("Bottom cannot remove measured points")
        lo[2] = bottom
        unknown = [x for x in unknown if x != "zmin"]
    if max_size is not None:
        size = np.asarray(max_size, dtype=float)
        if size.shape != (3,) or not np.all(size >= hi - lo):
            raise ValueError("Maximum dimensions must enclose the observed points")
        extra = size - (hi - lo)
        for i, a in enumerate("xyz"):
            if a + "min" in unknown:
                lo[i] -= extra[i]
            if a + "max" in unknown:
                hi[i] += extra[i]
        unknown = []
    bounds = np.r_[lo - padding, hi + padding]
    if padding < 0 or not np.isfinite(bounds).all() or np.any(lo >= hi):
        raise ValueError("Supply positive box extents, nonnegative padding and a surface bottom")
    return Obstacle(bounds.tolist(), unknown)


@dataclass(frozen=True)
class Payload:
    name: str
    arm: str
    size: list[float]
    tcp_from_box: list[list[float]]
    uncertain: list[str]


@dataclass(frozen=True)
class Scene:
    objects: dict[str, Obstacle]
    payload: Payload | None


def collision_scene(objects, *, previous=None) -> Scene:
    """Map unique names to obstacle() results. With previous=scene, replace changed
    objects by fresh measurements, retaining others. Remeasuring the held name
    after release returns it to the world. Discard stale snapshots after disturbance.
    """
    if not all(isinstance(k, str) and k and isinstance(v, Obstacle) for k, v in objects.items()):
        raise ValueError("Expected named obstacles")
    known = previous.objects if previous else {}
    held = previous.payload if previous else None
    return Scene({**known, **objects}, None if held and held.name in objects else held)


def attach_object(scene: Scene, name: str, arm: str, tcp: Pose6D) -> Scene:
    """After verified grasp, anchor a named measured obstacle at the corresponding
    SDK TCP pose and remove the static copy. Rigid estimate only, no slip sensing.
    """
    if scene.payload is not None or name not in scene.objects:
        raise ValueError("Need one measured object and an empty hand")
    world = scene.objects.copy()
    box = world.pop(name)
    lo, hi = np.array(box.bounds).reshape(2, 3)
    relative = geometry.invert_transform(sdk_pose(tcp).as_matrix()).copy()
    relative[:3, 3] += relative[:3, :3] @ ((lo + hi) / 2)
    return Scene(world, Payload(name, arm, (hi - lo).tolist(), relative.tolist(), box.uncertain))


def plan_scene(
    dual,
    head: Observation,
    paths,
    arm: str,
    scene: Scene,
    *,
    segment_boxes=None,
    free_segments=(),
    swivel=False,
    joint_margin_rad=0.0,
) -> PathPlan:
    """Like plan_paths for G1, using get_state('dual').data [left, right], a
    calibrated head capture from the same stationary body and a collision_scene.
    Includes both arms, fitted body/head, coupled left hand and any attached object.
    segment_boxes, free_segments and swivel work as in plan_paths.
    Checks only supplied volumes. .diagnostics['uncertain'] lists unbounded faces,
    never a clearance guarantee. Opening and rigid attachment fixed for this call.
    """
    return _measured(
        dual, head, paths, arm, scene, segment_boxes, free_segments, swivel, joint_margin_rad
    )


def plan_motion(
    dual,
    head: Observation,
    path,
    arm: str,
    scene: Scene,
    *,
    segment_boxes=None,
    joint_margin_rad=0.0,
) -> PathPlan:
    """Use cuRobo for G1 TCP path(s) of 1–8 absolute [x,y,z,qx,qy,qz,qw] rows.
    Accepts (N,7), ordered (alternatives,N,7), or a list of SDK Pose6D targets.
    PathPlan.poses keeps selected targets, not the earlier route or its clearance.
    Screens whole alternatives by
    necessary reach limits. Returns first verified route, trying at most floor(8/N)
    remaining alternatives. On failure see .diagnostics (resume_index if truncated).
    Supply get_state('dual').data [left, right] and a head capture's .data.
    Same fixed opening, segment_boxes and uncertainty as plan_scene.
    All legs allow detours. Checks retimed joint chords with both sphere and mesh
    models. No motion. On .ok, .segments[i] are absolute SDK trajectory waypoints
    for leg i, paired with .diagnostics['durations_s'][i]. Use all intermediate
    points. The requested poses alone do not describe this route. Remeasure and
    replan after any state, hand or environment change. No dynamics guarantee.
    """
    path = np.atleast_2d(_targets(path))
    if path.ndim not in (2, 3) or path.shape[-1] != 7 or not 1 <= path.shape[-2] <= 8:
        raise ValueError("Expected paths with 1–8 TCP targets")
    return _measured(
        dual, head, path, arm, scene, segment_boxes, (), False, joint_margin_rad, curobo=True
    )


def _measured(
    dual, head, paths, arm, scene, segment_boxes, free_segments, swivel, joint_margin_rad, **params
):
    if (
        arm not in ("left", "right")
        or not isinstance(dual, (list, tuple))
        or len(dual) != 2
        or not all(isinstance(s, ArmState) for s in dual)
    ):
        raise ValueError("Use get_state('dual').data [left, right] and a single planning arm")
    if not isinstance(head, Observation) or head.camera != "head" or head.camera_pose is None:
        raise ValueError("Use capture('head').data with a calibrated pose")
    states = dict(zip(("left", "right"), dual, strict=True))
    state = states.pop(arm)
    other, passive = states.popitem()
    obstacles = list(scene.objects.values())
    world = dict(
        passive=other,
        other=asdict(passive),
        head=asdict(head.camera_pose),
        names=list(scene.objects),
        payload=asdict(scene.payload) if scene.payload else None,
    )
    plan = _plan(
        state,
        paths,
        arm,
        [o.bounds for o in obstacles],
        segment_boxes,
        free_segments,
        swivel,
        joint_margin_rad,
        world=world,
        **params,
    )
    unknown = {k: v.uncertain for k, v in scene.objects.items() if v.uncertain}
    if scene.payload and scene.payload.uncertain:
        unknown[scene.payload.name] = scene.payload.uncertain
    plan.diagnostics["uncertain"] = unknown
    return plan
