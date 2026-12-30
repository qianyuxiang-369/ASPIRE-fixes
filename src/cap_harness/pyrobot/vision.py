"""Optional ASPIRE perception on an explicit SDK frame. No robot client or capture."""

import dataclasses
import os

import numpy as np
from pyrobot_sdk import Observation

from cap_harness import geometry
from cap_harness.contracts import (
    CameraObservation,
    ObjectGeometry,
    PointCloud,
    Pose,
    Segmentation,
    SegmentationSet,
)
from cap_harness.providers.sam3.client import DEFAULT_SAM3_URL, RGBFrame, Sam3Provider


def _frame(obs: Observation) -> str:
    return f"{obs.camera}@{obs.timestamp!r}"


def _provider():
    return Sam3Provider(base_url=os.environ.get("CAP_HARNESS_SAM3_URL", DEFAULT_SAM3_URL))


def segment_text(obs: Observation, query: str) -> SegmentationSet:
    """SAM3 on RGB. Check .ok, .error and .segmentations (highest score first)."""
    return _provider().segment_text(RGBFrame(obs.rgb, _frame(obs)), query)


def segment_points(obs: Observation, points_px) -> SegmentationSet:
    """SAM3 with one positive point [[x,y]] in original pixels. Same result as segment_text."""
    return _provider().segment_points(RGBFrame(obs.rgb, _frame(obs)), points_px)


def sdk_pose(p) -> Pose:
    return Pose([p.x, p.y, p.z], [p.qw, p.qx, p.qy, p.qz], "base_link")


def calibrated(obs: Observation) -> CameraObservation:
    for field in ("depth", "intrinsics", "camera_pose"):
        if getattr(obs, field) is None:
            raise ValueError(f"{obs.camera} missing {field} for 3D projection")
    k, p = obs.intrinsics, obs.camera_pose
    if (k.height, k.width) != obs.rgb.shape[:2]:
        raise ValueError("intrinsics do not match original RGB resolution")
    return CameraObservation(
        obs.rgb,
        np.where(np.isfinite(obs.depth) & (obs.depth > 0), obs.depth, 0),
        [[k.fx, 0, k.cx], [0, k.fy, k.cy], [0, 0, 1]],
        _frame(obs),
        sdk_pose(p),
        obs.timestamp,
    )


def mask_to_point_cloud(
    obs: Observation, segmentation: Segmentation, *, trim_depth=False
) -> PointCloud:
    """One same-frame Segmentation, aligned depth and calibration to base_link XYZ metres.
    Optional trim_depth removes optical-depth outliers outside the 1.5 IQR fences.
    """
    camera = calibrated(obs)
    if trim_depth:
        z = camera.depth_m
        depths = z[segmentation.mask & (z > 0)]
        if depths.size:
            lo, hi = np.percentile(depths, [25, 75])
            margin = 1.5 * (hi - lo)
            mask = segmentation.mask & (z >= lo - margin) & (z <= hi + margin)
            segmentation = dataclasses.replace(segmentation, mask=mask)
    return geometry.mask_to_point_cloud(camera, segmentation, target_frame="base_link")


def estimate_geometry(cloud: PointCloud) -> ObjectGeometry:
    """PCA box of the visible points, metres. .pose.position and .pose.quaternion_wxyz
    describe this box, not necessarily the full object or a robot target.
    """
    return geometry.estimate_oriented_bounding_box(cloud)


@dataclasses.dataclass(frozen=True)
class Surface:
    center: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    clipped: list[str]
    uncertain: list[str]


def _depth_cloud(obs):
    cam = calibrated(obs)
    valid = cam.depth_m > 0
    mask = Segmentation(valid, "depth", 1.0, obs.camera, cam.frame)
    return geometry.mask_to_point_cloud(cam, mask, target_frame="base_link"), valid


def _slice(obs, height, tolerance):
    cloud, valid = _depth_cloud(obs)
    rows, cols = np.nonzero(valid)
    pts = cloud.points
    use = np.abs(pts[:, 2] - height) <= tolerance
    distance = np.minimum.reduce([rows, cols, valid.shape[0] - 1 - rows, valid.shape[1] - 1 - cols])
    return pts[use], distance[use]


def measure_surface(observations, height: float, *, tolerance=0.003) -> Surface:
    """Largest connected horizontal patch at base_link Z in metres from one or more
    calibrated RGB-D observations of a static surface. .minimum/.maximum/.center are
    XYZ arrays of the visible extent. .clipped lists limits at the image boundary
    (xmin, xmax, ymin, ymax). .uncertain includes clipped and poorly supported edges
    of an axis-aligned rectangle. A clipped center is incomplete. Combine distinct views
    of the same surface to measure missing edges. Occluded regions can remain unseen.
    """
    from scipy.ndimage import label

    views = [observations] if isinstance(observations, Observation) else observations
    points, distances = zip(*(_slice(o, height, tolerance) for o in views))
    p, border = np.vstack(points), np.concatenate(distances)
    if len(p) < 4:
        raise ValueError("Too few depth points at requested height")
    # Occupied cells, not pixel counts: a close camera can oversample a tiny patch.
    xy = p[:, :2]
    cell = max(0.005, np.ptp(xy, axis=0).max() / 1024)
    i, j = np.floor((xy - xy.min(axis=0)) / cell).astype(int).T
    grid = np.zeros((i.max() + 1, j.max() + 1), bool)
    grid[i, j] = True
    labels, _ = label(grid, np.ones((3, 3)))
    keep = labels[i, j] == np.bincount(labels[grid]).argmax()
    region = p[keep]
    lo, hi = region.min(axis=0), region.max(axis=0)
    lo[2] = hi[2] = np.median(region[:, 2])
    # Depth noise also spreads projected XY samples. Allow one robust standard
    # deviation (normal-scaled MAD), at most one cell, for edge support only.
    scatter = 1.4826 * np.median(np.abs(region[:, 2] - lo[2]))
    support = cell / 2 + min(scatter, cell)
    clipped, uncertain = [], []
    boundary = border[keep]
    for axis, name in enumerate("xy"):
        for suffix, edge in (("min", lo[axis]), ("max", hi[axis])):
            distance = np.abs(region[:, axis] - edge)
            if np.all(boundary[distance < cell / 2] < 5):
                clipped.append(name + suffix)
            elif np.ptp(region[distance < support, 1 - axis]) >= 0.1 * (
                hi[1 - axis] - lo[1 - axis]
            ):
                continue
            uncertain.append(name + suffix)
    return Surface((lo + hi) / 2, lo, hi, clipped, uncertain)


RECORDS = (SegmentationSet, Segmentation, PointCloud, ObjectGeometry, Pose, Surface)
