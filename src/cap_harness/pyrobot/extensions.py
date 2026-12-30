"""Single opt-in catalog for policy discovery, compilation, execution and packaging."""

from dataclasses import fields
import inspect
import os

SWITCHES = ("vision", "planning", "scene", "grasps")
GROUPS = (*SWITCHES, "curobo")


PROVIDERS = {
    "vision": ("CAP_HARNESS_SAM3_URL", "ASPIRE_PYROBOT_SAM3_REVISION"),
    "grasps": ("CAP_HARNESS_GRASPNET_URL", "ASPIRE_PYROBOT_GRASPNET_REVISION"),
    "curobo": ("ASPIRE_PYROBOT_CUROBO_PORT", "ASPIRE_PYROBOT_CUROBO_REVISION"),
}


def provider_env(active):
    return {
        key: os.environ[key]
        for group, keys in PROVIDERS.items()
        if active[group]
        for key in keys
        if key in os.environ
    }


def provider_revisions():
    """Only persist revision labels, never provider URLs or embedded credentials."""
    active = features()
    return {k: os.environ[rev] for k, (_, rev) in PROVIDERS.items() if active[k] and os.getenv(rev)}


def features(record=None):
    """Read explicit runtime switches, or only the original switches in a saved record."""
    if record is not None:
        return {k: record.get(k, False) for k in GROUPS}
    flags = {k: os.getenv("ASPIRE_PYROBOT_" + k.upper()) == "1" for k in SWITCHES}
    flags["curobo"] = bool(os.getenv("ASPIRE_PYROBOT_CUROBO_PORT"))
    flags["scene"] |= flags["curobo"] or flags["grasps"]
    return flags


def _group(functions, *types):
    return (
        {f.__name__: f for f in functions},
        {cls.__name__: [f.name for f in fields(cls)] for cls in types},
    )


def catalog(*, vision=False, planning=False, scene=False, grasps=False, curobo=False):
    """Delay algorithm imports until selected. No model or service is loaded here."""
    result = {}
    if vision or grasps:
        from cap_harness.errors import ApiError
    if vision:
        from . import vision as v

        result["vision"] = _group(
            (
                v.segment_text,
                v.segment_points,
                v.mask_to_point_cloud,
                v.estimate_geometry,
                v.measure_surface,
            ),
            *v.RECORDS,
            ApiError,
        )
    if planning or scene or curobo:
        from .planning import PathPlan
    if planning:
        from .planning import axial_grasps, plan_paths, plan_view

        result["planning"] = _group((axial_grasps, plan_paths, plan_view), PathPlan)
    if scene:
        from cap_harness.contracts import PointCloud

        from . import scene as s

        result["scene"] = _group(
            (
                s.fuse_clouds,
                s.depth_visibility,
                s.obstacle,
                s.collision_scene,
                s.attach_object,
                s.plan_scene,
            ),
            PointCloud,
            s.Obstacle,
            s.Payload,
            s.Scene,
            PathPlan,
        )
    if curobo:
        from .scene import plan_motion

        result["curobo"] = _group((plan_motion,), PathPlan)
    if grasps:
        from cap_harness.contracts import GraspCandidate, GraspSet, Pose

        from .grasps import contact_grasps, grasp_paths

        result["grasps"] = _group(
            (contact_grasps, grasp_paths), GraspCandidate, GraspSet, Pose, ApiError
        )
    return result


def descriptions(*, grouped=False, signature=str):
    result = {}
    for key, (functions, records) in catalog(**features()).items():
        docs = {
            name: f"{name}{signature(inspect.signature(f))} {inspect.getdoc(f)}"
            for name, f in functions.items()
        }
        result[key] = (
            docs if key == "planning" and not grouped else dict(functions=docs, records=records)
        )
    return result
