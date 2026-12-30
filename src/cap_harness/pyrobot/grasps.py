"""Optional ASPIRE Contact-GraspNet proposals and calibrated tool conversion."""

from dataclasses import replace
import os

import numpy as np
from scipy.spatial.transform import Rotation

from cap_harness import geometry
from cap_harness.contracts import GraspSet, PointCloud
from cap_harness.providers.graspnet import DEFAULT_GRASPNET_URL, ContactGraspNetProvider

from .vision import _frame, sdk_pose


def contact_grasps(
    target: PointCloud, *, view=None, scene_point_cloud=None, max_candidates=5
) -> GraspSet:
    """Unverified parallel-gripper candidates from a base_link object cloud, with
    optional surrounding cloud. Optional SDK view specifies optical axes for inference;
    poses and contact points are always returned in base_link. Check .ok and .grasps.
    width_m is a client default, not a hand command. Model results may vary.
    """
    provider = ContactGraspNetProvider(
        base_url=os.getenv("CAP_HARNESS_GRASPNET_URL", DEFAULT_GRASPNET_URL)
    )
    if target.frame != "base_link":
        raise ValueError("Expected a base_link target")
    if view is not None:
        if view.camera_pose is None:
            raise ValueError("Need the pose of the selected view")
        frame = _frame(view)
        world = sdk_pose(view.camera_pose).as_matrix()
        inverse = geometry.invert_transform(world)

        def project(cloud):
            return geometry.transform_point_cloud(
                cloud, inverse, source_frame="base_link", target_frame=frame
            )

        target = project(target)
        if scene_point_cloud is not None:
            scene_point_cloud = project(scene_point_cloud)
    result = provider.generate_grasps(
        target, scene_point_cloud=scene_point_cloud, max_candidates=max_candidates
    )
    if view is None or not result.ok:
        return result
    converted = []
    for g in result.grasps:
        meta = dict(g.metadata)
        if "contact_point" in meta:
            p = geometry.transform_points([meta["contact_point"]], world)[0]
            meta["contact_point"] = tuple(p.tolist())
        pose = geometry.matrix_to_pose(world @ g.transform, frame="base_link")
        converted.append(replace(g, pose=pose, metadata=meta))
    return replace(
        result,
        grasps=converted,
        diagnostics={**result.diagnostics, "model_frame": frame, "frame": "base_link"},
    )


def grasp_paths(
    grasps: GraspSet,
    tcp_to_center,
    *,
    standoff=(0.0,),
    tool_approach=(0, 1, 0),
    tool_closing=(0, 0, 1),
):
    """Project Contact-GraspNet contacts onto their approach axes and map to TCP
    paths for a tool with a measured local center offset (m) and orthogonal axes.
    Default axes describe the reduced G1 hand. standoff is a list of distances
    back along approach, one per pose. Returns (2*N, poses, 7) XYZ+XYZW for
    plan_paths or plan_scene. Alternatives 2*i and 2*i+1 use opposite closing
    directions on candidate i. No IK, collision or grip success implied.
    """
    axes = np.array([tool_approach, tool_closing], dtype=float)
    if axes.shape != (2, 3) or not np.allclose(axes @ axes.T, np.eye(2)):
        raise ValueError("Use two orthogonal unit tool axes")
    tool = np.vstack([np.cross(*axes), axes])
    offsets = np.asarray(standoff, dtype=float)
    if offsets.ndim != 1 or not 1 <= offsets.size <= 256 or not np.all(offsets >= 0):
        raise ValueError("Supply 1–256 nonnegative standoff distances")
    if np.shape(tcp_to_center) != (3,):
        raise ValueError("Supply the local XYZ offset from TCP to grip center")
    paths = []
    for g in grasps.grasps:
        c = g.metadata.get("contact_point")
        if g.frame != "base_link" or c is None:
            raise ValueError("Need Contact-GraspNet contacts in base_link")
        # ASPIRE's local +90 deg correction gives (row, -closing, approach).
        x, y, z = g.transform[:3, :3].T
        origin = g.pose.position
        center = origin + z * (z @ (c - origin))
        for sign in (1, -1):
            rot = np.column_stack((sign * x, z, -sign * y)) @ tool
            xyz = center - rot @ tcp_to_center - offsets[:, None] * z
            quat = Rotation.from_matrix(rot).as_quat()
            paths.append(np.c_[xyz, np.tile(quat, (len(xyz), 1))])
    return np.array(paths).reshape(-1, len(offsets), 7)
