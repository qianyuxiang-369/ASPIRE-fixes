"""S2 tabletop feature fits on metric head-camera points in base_link."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HALF_HEIGHT_M = 0.0135


def horizontal_pose(xyz, yaw_deg):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
    pose[:3, 3] = xyz
    return pose


def _fin_angles():
    # Four radial samples along each curved rib, in the casting frame.
    starts = np.array([149.3, 167.8, 186.8, 205.8, 225.3, 339.3, 358.3, 17.3, 36.8, 55.8])
    regular = starts[:, None] - [0, 5.21, 10.01, 13.86]
    ends = [
        [128.61, 124.1, 120, 116.71],
        [317.61, 313.1, 309, 305.71],
        [242.61, 238.1, 234, 230.71],
        [71.11, 66.6, 62.5, 59.21],
        [np.nan, 84, 80.97, 78.41],
        [np.nan, 104, 99.9, 98.41],
        [np.nan, 277.27, 274.34, 271.87],
    ]
    return np.vstack((regular, ends)).T


def _casting_clock(local):
    radius = np.linalg.norm(local[:, :2], axis=1)
    angles = np.degrees(np.arctan2(local[:, 1], local[:, 0])) % 360
    bands = np.searchsorted([0.021, 0.0275, 0.0345, 0.0415, 0.046], radius)
    tall = (local[:, 2] > 0.0065) & (local[:, 2] < 0.017)
    scores = np.zeros(1440)
    count = 0
    for i, row in enumerate(_fin_angles(), 1):
        samples = angles[tall & (bands == i)]
        count += len(samples)
        hist = np.bincount(np.rint(samples * 4).astype(int) % 1440, minlength=1440)
        smooth = gaussian_filter1d(hist.astype(float), 5, mode="wrap")
        for angle in row[np.isfinite(row)]:
            scores += np.roll(smooth, -round(angle * 4))
    if count < 40 or scores.max() < 1.15 * scores.mean():
        raise ValueError("casting ribs unresolved")
    # Repeated fins also match after a large rotation. One side has a
    # rib-free sector interrupted by a single short fin, opposite a bridge.
    bins = np.rint(angles * 4).astype(int) % 1440
    hist = np.bincount(bins[tall & (bands >= 1) & (bands <= 4)], minlength=1440)
    gap = np.r_[4 * 240 : 4 * 266, 4 * 282 : 4 * 296]
    missing = sum(np.roll(hist, -offset) for offset in gap)
    bridge = (radius > 0.020) & (radius < 0.034) & (local[:, 2] > -0.003)
    low = np.bincount(bins[bridge & (local[:, 2] < 0.0015)], minlength=1440)
    floor = sum(np.roll(low, -offset) for offset in range(4 * 65, 4 * 116))
    penalized = scores - (missing + floor) * scores.mean() / count * 6
    return float(penalized.argmax()) / 4


def estimate_casting(mask, head):
    """Estimate the workpiece center, support height and clock from visible ribs."""
    if len(mask) < 100:
        raise ValueError("too few casting points")
    low = np.percentile(mask[:, 2], 5)
    top = mask[mask[:, 2] > low + 0.004]
    if len(top) < 40:
        raise ValueError("casting top unresolved")
    xy = np.percentile(top[:, :2], [2, 98], axis=0).mean(axis=0)
    high = mask[mask[:, 2] > low + 0.010]
    if len(high) >= 40:
        xy = (xy + np.percentile(high[:, :2], [2, 98], axis=0).mean(axis=0)) / 2
    radius = np.linalg.norm(head[:, :2] - xy, axis=1)
    ring = head[(radius >= 0.060) & (radius <= 0.068) & (abs(head[:, 2] - low) < 0.03)]
    if len(ring) < 40:
        raise ValueError("casting support unresolved")
    table = np.median(ring[:, 2])
    center = np.r_[xy, table + HALF_HEIGHT_M]
    yaw = _casting_clock(head[radius < 0.05] - center)
    return horizontal_pose(center, yaw)


def estimate_rotary(head, table_z, *, fit_normal=False):
    """Find a horizontal face with a guide, two supports and an eccentric pin."""
    region = head[
        (np.linalg.norm(head[:, :2], axis=1) < 1.0) & (abs(head[:, 2] - table_z - 0.100) < 0.032)
    ]
    if len(region) < 100:
        raise ValueError("rotary surface missing")
    levels, counts = np.unique(np.round(region[:, 2] / 0.002), return_counts=True)
    slab = region[abs(region[:, 2] - 0.002 * levels[counts.argmax()]) < 0.0035]
    if len(slab) < 100:
        raise ValueError("rotary plane unresolved")
    # Use the densest face-sized patch to exclude the vertical spindle.
    counts = cKDTree(slab[:, :2]).query_ball_point(slab[:, :2], 0.048, return_length=True)
    seed = slab[counts.argmax(), :2]
    face = slab[np.linalg.norm(slab[:, :2] - seed, axis=1) < 0.05]
    plane, _, rank, _ = np.linalg.lstsq(
        np.c_[face[:, :2], np.ones(len(face))], face[:, 2], rcond=None
    )
    if len(face) < 100 or rank < 3 or np.linalg.norm(plane[:2]) > 0.15:
        raise ValueError("invalid rotary plane")
    height = region[:, 2] - (region[:, :2] @ plane[:2] + plane[2])
    tip = region[
        (height > 0.017) & (height < 0.022) & (np.linalg.norm(region[:, :2] - seed, axis=1) < 0.010)
    ]
    if len(tip) < 3:
        raise ValueError("rotary center guide unresolved")
    center = tip[:, :2].mean(axis=0)
    delta = region[:, :2] - center
    radius = np.linalg.norm(delta, axis=1)
    raised = (height > 0.0035) & (height < 0.015)
    outer = delta[raised & (radius > 0.036) & (radius < 0.044)]
    if len(outer) == 0:
        raise ValueError("rotary eccentric pin unresolved")
    sparse_pin = len(outer) == 1
    axis = outer.mean(axis=0)
    if np.linalg.norm(axis) < 0.034:
        raise ValueError("ambiguous rotary eccentric pin")
    clock = np.arctan2(axis[1], axis[0]) - np.radians(254)
    # The head sees only one side of the guide. Its tip can bias the center
    # by several mm, which also biases the heading measured from the pin.
    # Fit the three lower landmarks together with equal weight per feature.
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    features = [axis]
    for offset in (48.721, 131.279):
        aligned = np.cos(angles - clock - np.radians(offset)) > np.cos(np.radians(16))
        post = delta[raised & aligned & (radius > 0.024) & (radius < 0.033)]
        if len(post) < 3:
            raise ValueError("rotary support posts inconsistent")
        features.append(post.mean(axis=0))
    phi = np.radians([254, 48.721, 131.279])
    template = np.column_stack((np.cos(phi), np.sin(phi))) * np.array(
        [[0.0395], [0.0288], [0.0288]]
    )
    observed = np.asarray(features)
    a = template - template.mean(axis=0)
    b = observed - observed.mean(axis=0)
    clock = np.arctan2(a[:, 0] @ b[:, 1] - a[:, 1] @ b[:, 0], np.sum(a * b))
    c, s = np.cos(clock), np.sin(clock)
    offsets = observed - template @ np.array([[c, s], [-s, c]])
    shift = offsets.mean(axis=0)
    if sparse_pin and (len(tip) < 6 or np.linalg.norm(offsets - shift, axis=1).max() > 0.0015):
        raise ValueError("rotary eccentric pin unresolved")
    if np.linalg.norm(shift) > 0.005 or np.linalg.norm(offsets - shift, axis=1).max() > 0.003:
        raise ValueError("rotary landmark fit inconsistent")
    center = center + shift
    # The supports have the same height and a longer visible baseline than
    # the partially occluded tip. Refine their centers around the fitted pose.
    supports = []
    for point in template[1:] @ np.array([[c, s], [-s, c]]) + center:
        patch = region[
            raised & (height < 0.008) & (np.linalg.norm(region[:, :2] - point, axis=1) < 0.006)
        ]
        if len(patch) >= 8:
            supports.append(patch[:, :2].mean(axis=0))
    # A single pin return only disambiguates the ordering of two fully
    # observed posts. Never estimate the heading from one pixel alone.
    if sparse_pin and (
        len(supports) != 2
        or abs(np.linalg.norm(supports[0] - supports[1]) - 0.038) > 0.001
    ):
        raise ValueError("rotary eccentric pin unresolved")
    if len(supports) == 2:
        axis = supports[0] - supports[1]
        if abs(np.linalg.norm(axis) - 0.038) < 0.002:
            clock = np.arctan2(axis[1], axis[0])
    pose = horizontal_pose([*center, center @ plane[:2] + plane[2]], np.degrees(clock))
    if fit_normal:
        # Prefer the wide-baseline table plane normal (far less noisy than a 50 mm face patch).
        normal = None
        x, y, z = head.T
        pad = head[(x > 0.43) & (x < 0.82) & (np.abs(y) < 0.28) & (np.abs(z - table_z) < 0.012)]
        for _ in range(3):
            if len(pad) < 150:
                pad = np.empty((0, 3))
                break
            c_pad = np.median(pad, axis=0)
            vals, vecs = np.linalg.eigh(np.cov(pad.T))
            n_cand = vecs[:, 0]
            pad = pad[np.abs((pad - c_pad) @ n_cand) < 0.002]
            if vals[1] >= 0.0004 and abs(n_cand[2]) >= 0.99:
                normal = n_cand * np.sign(n_cand[2])
        if normal is None:
            normal = np.r_[-plane[:2], 1.0]
            normal /= np.linalg.norm(normal)
        y_axis = np.cross(normal, pose[:3, 0])
        y_axis /= np.linalg.norm(y_axis)
        pose[:3, :3] = np.column_stack((np.cross(y_axis, normal), y_axis, normal))
    return pose
