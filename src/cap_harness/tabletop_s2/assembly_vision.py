"""Local RGB-D registration against scene_v7 part and fixture dimensions (metres)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .registry import scene_path
from .rotary_vision import HALF_HEIGHT_M, horizontal_pose

CLOCKS = {"B1": 183.1216, "B2": 151.1216}


def default_sdf_path() -> Path:
    """Path to the scene_v7 casting signed-distance field."""
    return scene_path().with_name("disk_sdf.npz")


@lru_cache(maxsize=2)
def _field(path: Path):
    with np.load(path, allow_pickle=False) as cad:
        return cad["mm"].astype(np.float32), cad["origin"], float(cad["pitch"])


def estimate_table_z(points: np.ndarray) -> float:
    """Estimate the horizontal desk surface height z [m] from a base_link head cloud."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 150:
        raise ValueError("insufficient points for table height")
    x, y, z = pts.T
    slab = pts[(x > 0.38) & (x < 0.88) & (np.abs(y) < 0.35) & (z > 0.65) & (z < 0.95)]
    if len(slab) < 150:
        raise ValueError("table surface missing")
    bins, counts = np.unique(np.round(slab[:, 2] / 0.004), return_counts=True)
    mode_z = 0.004 * float(bins[counts.argmax()])
    band = slab[np.abs(slab[:, 2] - mode_z) < 0.012]
    if len(band) < 100:
        raise ValueError("table plane unresolved")
    return float(np.median(band[:, 2]))


def fit_part(
    points: np.ndarray,
    prior: np.ndarray,
    path: Path | None = None,
    *,
    gripped: bool = False,
    max_shift_mm: float = 6.0,
    max_rot_deg: float = 6.0,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Fit a small 6-DOF correction against the casting CAD SDF.

    Requires support across the part and a well-conditioned Jacobian.
    """
    sdf_path = default_sdf_path() if path is None else Path(path)
    field, origin, pitch = _field(sdf_path)
    pts = np.asarray(points, dtype=np.float64)
    prior_m = np.asarray(prior, dtype=np.float64)
    local = (pts - prior_m[:3, 3]) @ prior_m[:3, :3]
    radius = np.linalg.norm(local[:, :2], axis=1)
    keep = (radius < 0.052) & (radius > 0.009) & (np.abs(local[:, 2]) < 0.0185)
    if gripped:
        # The pad lips extend just inside the outer rim once the jaw closes.
        keep &= radius < 0.044
    else:
        # Ignore the face of the fixture and data from the underside.
        keep &= local[:, 2] > -0.008
    sample = local[keep]
    if len(sample) < 80:
        raise ValueError("insufficient casting surface")
    sample = sample[:: max(1, len(sample) // 2500)]

    rot_scale = 0.025  # 1 unit = 0.025 rad (~1.43 deg)

    def residual(x: np.ndarray) -> np.ndarray:
        q = (sample - x[:3] * 0.001) @ Rotation.from_rotvec(x[3:] * rot_scale).as_matrix()
        grid = (q - origin) / pitch
        # Float64 output is necessary for numerical differentiation.
        return map_coordinates(field, grid.T, order=1, mode="nearest", output=np.float64)

    rot_bound = max(np.radians(max_rot_deg) / rot_scale, 1.0)
    bounds = np.array(
        [max_shift_mm, max_shift_mm, max_shift_mm, rot_bound, rot_bound, rot_bound * 1.5]
    )
    fit = least_squares(
        residual,
        np.zeros(6),
        bounds=(-bounds, bounds),
        loss="soft_l1",
        f_scale=0.45,
        max_nfev=85,
    )
    inliers = np.abs(fit.fun) < 1.2
    rms = float(np.sqrt(np.mean(fit.fun[inliers] ** 2))) if inliers.any() else float("inf")
    if (
        not fit.success
        or np.any(fit.active_mask)
        or int(inliers.sum()) < max(65, int(0.50 * len(sample)))
    ):
        raise ValueError("casting registration inconsistent")
    spread = np.linalg.eigvalsh(np.cov(sample[inliers, :2].T))
    sv = np.linalg.svd(fit.jac[inliers], compute_uv=False)
    if spread[0] < 0.0085**2 or sv[-1] < 0.015 * sv[0] or sv[0] < 1.0:
        raise ValueError("casting registration underconstrained")
    correction = np.eye(4)
    correction[:3, 3] = fit.x[:3] * 0.001
    correction[:3, :3] = Rotation.from_rotvec(fit.x[3:] * rot_scale).as_matrix()
    stats = {
        "inliers": int(inliers.sum()),
        "total_samples": int(len(sample)),
        "rms_mm": rms,
        "shift_mm": float(np.linalg.norm(fit.x[:3])),
        "rotation_deg": float(np.degrees(np.linalg.norm(fit.x[3:]) * rot_scale)),
    }
    return prior_m @ correction, stats


def refit_desk_casting(head, prior):
    """Recover the same part after withdrawal even if the open jaws split its mask."""
    disk, stats = fit_part(head, prior, gripped=False)
    if (
        stats["inliers"] < 250
        or stats["rms_mm"] > 0.8
        or stats["shift_mm"] > 5.0
        or stats["rotation_deg"] > 5.0
        or disk[2, 2] < np.cos(np.radians(5))
    ):
        raise ValueError("unconfirmed desk casting")
    return disk, stats


def _table_normal(points: np.ndarray, table_z: float) -> np.ndarray:
    x, y, z = points.T
    pad = points[(x > 0.43) & (x < 0.82) & (np.abs(y) < 0.28) & (np.abs(z - table_z) < 0.012)]
    for _ in range(3):
        if len(pad) < 150:
            raise ValueError("table plane unresolved")
        center = np.median(pad, axis=0)
        values, vectors = np.linalg.eigh(np.cov(pad.T))
        normal = vectors[:, 0]
        pad = pad[np.abs((pad - center) @ normal) < 0.002]
    if values[1] < 0.0004 or abs(normal[2]) < 0.99:
        raise ValueError("invalid table plane")
    return normal * np.sign(normal[2])


def estimate_spindle(head: np.ndarray, table_z: float) -> np.ndarray:
    """Fit the round nose, central pin and back plate on the left of the fixed station."""
    up = _table_normal(head, table_z)
    x, y, z = head.T
    region = head[
        (x > 0.45)
        & (x < 0.76)
        & (y > 0.01)
        & (y < 0.245)
        & (z > table_z + 0.035)
        & (z < table_z + 0.166)
    ]
    if len(region) < 200:
        raise ValueError("spindle missing")
    region = region[:: max(1, len(region) // 3000)]

    def axes(theta: float) -> np.ndarray:
        forward = np.array([-np.cos(theta), -np.sin(theta), 0.0])
        right = np.cross(up, forward)
        right /= np.linalg.norm(right)
        return np.column_stack((right, up, np.cross(right, up)))

    def residual(params: np.ndarray) -> np.ndarray:
        u, v, w = ((region - params[:3]) @ axes(params[3])).T
        radius = np.hypot(u, v)
        nose = np.maximum(radius - 0.047, np.abs(w + 0.0245) - 0.0245)
        pin = np.maximum(radius - 0.005125, np.abs(w - 0.015) - 0.015)
        # Spindle upright is skewed 2.84 deg relative to the nose in CAD.
        du = u + 0.003596
        dv = v + 0.020936
        dw = w + 0.04888
        px = -0.049604 * du - 0.998769 * dw
        py = -0.998769 * du + 0.049604 * dw
        plate = np.maximum.reduce(
            (np.abs(px) - 0.007, np.abs(py) - 0.064304, np.abs(dv) - 0.071971)
        )
        return np.minimum(np.minimum(nose, pin), plate)

    center = np.median(region, axis=0)
    center[2] = table_z + 0.093
    best = None
    for angle in (25, 38, 50):
        theta = np.radians(angle)
        start = center + axes(theta)[:, 2] * 0.022
        fit = least_squares(
            residual,
            np.r_[start, theta],
            loss="soft_l1",
            f_scale=0.0015,
            max_nfev=50,
        )
        if best is None or fit.cost < best.cost:
            best = fit
    assert best is not None
    pose = np.eye(4)
    pose[:3, :3] = axes(best.x[3])
    pose[:3, 3] = best.x[:3]
    u, v, w = ((region - best.x[:3]) @ pose[:3, :3]).T
    front = (np.hypot(u, v) < 0.046) & (np.abs(w) < 0.0025)
    pin = (np.hypot(u, v) < 0.008) & (w > 0.01) & (w < 0.033)
    if (
        not best.success
        or not 0 < best.x[3] < np.pi / 2
        or front.sum() < 60
        or pin.sum() < 5
        or np.mean(np.abs(best.fun) < 0.003) < 0.55
    ):
        raise ValueError("spindle landmarks unresolved")
    return pose


def measure_drum_axis(
    points: np.ndarray, rotary_pose: np.ndarray
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Fit the rotary turntable drum center (xy in rotary_pose frame) from wrist/head depth.

    Turntable drum CAD radius tapers linearly from 46.93 mm at z=0 to 45.83 mm at z=-26 mm
    and 45.00 mm at z=-46 mm below the rotary face.
    """
    pts = np.asarray(points, dtype=np.float64)
    rot = np.asarray(rotary_pose, dtype=np.float64)
    local = (pts - rot[:3, 3]) @ rot[:3, :3]
    z = local[:, 2]
    r = np.linalg.norm(local[:, :2], axis=1)
    r_expected = np.interp(z, [-0.046, -0.026, 0.0], [0.0450, 0.04583, 0.04693])
    keep = (z < -0.002) & (z > -0.045) & (np.abs(r - r_expected) < 0.006)
    sample = local[keep]
    if len(sample) < 40:
        raise ValueError("turntable drum surface unresolved")
    sample = sample[:: max(1, len(sample) // 2000)]
    rv = np.interp(sample[:, 2], [-0.046, -0.026, 0.0], [0.0450, 0.04583, 0.04693])

    def res(xy: np.ndarray) -> np.ndarray:
        return np.hypot(sample[:, 0] - xy[0], sample[:, 1] - xy[1]) - rv

    fit = least_squares(
        res,
        np.zeros(2),
        bounds=(-0.015, 0.015),
        loss="cauchy",
        f_scale=0.0008,
        max_nfev=40,
    )
    inliers = np.abs(fit.fun) < 0.0025
    if not fit.success or int(inliers.sum()) < 25:
        raise ValueError("turntable drum fit inconsistent")
    rms_mm = float(np.sqrt(np.mean(fit.fun[inliers] ** 2)) * 1000.0)
    return fit.x.copy(), {"inliers": int(inliers.sum()), "rms_mm": rms_mm}


def measure_fixture_face_offset(
    points: np.ndarray,
    fixture_pose: np.ndarray,
    xy: np.ndarray,
    *,
    fixture: str = "rotary",
) -> float | None:
    """Measure fixture face axial offset dz [m] in the same camera frame as `points`."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 30:
        return None
    fix = np.asarray(fixture_pose, dtype=np.float64)
    local = (pts - fix[:3, 3]) @ fix[:3, :3]
    r = np.hypot(local[:, 0] - float(xy[0]), local[:, 1] - float(xy[1]))
    z = local[:, 2]
    r_min = 0.014 if fixture == "rotary" else 0.010
    z_max = 0.008 if fixture == "rotary" else 0.007
    slab = z[(r > r_min) & (r < 0.045) & (z > -0.009) & (z < z_max)]
    if len(slab) < 25:
        return None
    bins, counts = np.unique(np.round(slab / 0.0015), return_counts=True)
    prominent = bins[counts >= max(8, int(0.20 * counts.max()))]
    if len(prominent) == 0:
        return None
    # The flat fixture face is the lowest prominent horizontal plane (pins/posts sit higher).
    z0 = 0.0015 * float(prominent.min())
    band = slab[np.abs(slab - z0) < 0.0025]
    if len(band) < 20:
        return None
    dz = float(np.median(band))
    if abs(dz) > 0.008:
        return None
    return dz


def verify_part_seated(
    points: np.ndarray,
    fixture_pose: np.ndarray,
    *,
    fixture: str = "rotary",
    path: Path | None = None,
) -> dict[str, object]:
    """Compare seated vs raised casting hypotheses against observed depth after release."""
    fix = np.asarray(fixture_pose, dtype=np.float64)
    if fixture not in ("rotary", "spindle"):
        return {"ok": False, "seated": False, "reason": "unknown_fixture"}
    clocks = CLOCKS if fixture == "rotary" else {"B1": CLOCKS["B1"]}
    best_seated = None
    best_branch = None
    for branch, clock in clocks.items():
        prior = fix @ horizontal_pose([0.0, 0.0, HALF_HEIGHT_M], clock)
        try:
            fitted, stats = fit_part(
                points, prior, path=path, gripped=False, max_shift_mm=8.0, max_rot_deg=8.0
            )
        except ValueError:
            continue
        if best_seated is None or stats["rms_mm"] < best_seated[1]["rms_mm"]:
            best_seated = (fitted, stats)
            best_branch = branch

    if best_seated is None:
        return {
            "ok": False,
            "seated": False,
            "fixture": fixture,
            "reason": "casting_not_found_on_fixture",
        }

    fitted, stats = best_seated
    rel = np.linalg.inv(fix) @ fitted
    lateral_mm = float(np.hypot(rel[0, 3], rel[1, 3]) * 1000.0)
    axial_mm = float((rel[2, 3] - HALF_HEIGHT_M) * 1000.0)
    tilt_deg = float(np.degrees(np.arccos(np.clip(rel[2, 2], -1.0, 1.0))))

    # Also test a raised (on pin tip, +13 mm) hypothesis to rule out a false positive.
    raised_rms = float("inf")
    for clock in clocks.values():
        raised_prior = fix @ horizontal_pose([0.0, 0.0, HALF_HEIGHT_M + 0.013], clock)
        try:
            _, rstats = fit_part(
                points, raised_prior, path=path, gripped=False, max_shift_mm=6.0, max_rot_deg=8.0
            )
            raised_rms = min(raised_rms, float(rstats["rms_mm"]))
        except ValueError:
            continue

    clock = float(np.degrees(np.arctan2(rel[1, 0], rel[0, 0])))
    clock_error = (clock - clocks[best_branch] + 180.0) % 360.0 - 180.0
    # Visual branch verification rejects a wrong branch (B1 vs B2 is 32 deg apart)
    # while tolerating head-camera fixture yaw noise (~1-3 deg) and SDF fit jitter.
    seated_ok = (
        abs(clock_error) <= 6.0
        and lateral_mm <= 4.0
        and abs(axial_mm) <= 4.0
        and tilt_deg <= 4.0
        and float(stats["rms_mm"]) <= min(1.8, raised_rms - 0.15)
    )
    return {
        "ok": True,
        "seated": bool(seated_ok),
        "fixture": fixture,
        "branch": best_branch,
        "clock_error_deg": round(clock_error, 4),
        "lateral_mm": round(lateral_mm, 3),
        "axial_mm": round(axial_mm, 3),
        "tilt_deg": round(tilt_deg, 3),
        "rms_mm": round(float(stats["rms_mm"]), 3),
        "raised_rms_mm": None if not np.isfinite(raised_rms) else round(raised_rms, 3),
        "inliers": int(stats["inliers"]),
        "part_matrix": fitted,
    }


def verify_seating_views(views, fix, fixture):
    """Compare independent registrations, never concatenate uncalibrated camera clouds."""
    valid = []
    evidence = {}
    for name, points in views:
        result = verify_part_seated(points, fix, fixture=fixture)
        # The gripper can hide most of the nose. Use a local front-face crop
        # to exclude pin and fixture returns before declaring a missing part.
        if fixture == "spindle" and not result["ok"]:
            local = (points - fix[:3, 3]) @ fix[:3, :3]
            radius = np.linalg.norm(local[:, :2], axis=1)
            crop = points[(radius > 0.012) & (radius < 0.048) & (local[:, 2] > 0.009)]
            result = verify_part_seated(crop, fix, fixture=fixture)
        evidence[name] = {k: v for k, v in result.items() if k != "part_matrix"}
        if result["ok"]:
            valid.append((name, result))
    failure = dict(ok=False, seated=False, fixture=fixture, views=evidence)
    if not valid:
        return dict(failure, reason="casting_not_found_on_fixture")
    name, best = valid[0]
    for _, other in valid[1:]:
        if (
            best["seated"] != other["seated"]
            or best["branch"] != other["branch"]
            or np.linalg.norm(best["part_matrix"][:3, 3] - other["part_matrix"][:3, 3]) > 0.006
        ):
            return dict(failure, reason="conflicting_views")
    return dict(
        best,
        camera=name,
        views=evidence,
        reason=None if best["seated"] else "seating_not_confirmed",
    )


def measure_spindle_axis(points, face):
    """Refine the centre of the 47 mm nose from its cylindrical side wall."""
    local = (points - face[:3, 3]) @ face[:3, :3]
    radius = np.linalg.norm(local[:, :2], axis=1)
    xy = local[(abs(radius - 0.047) < 0.005) & (local[:, 2] < -0.003) & (local[:, 2] > -0.040), :2]
    if len(xy) < 25:
        raise ValueError("spindle rim missing")
    fit = least_squares(
        lambda v: np.linalg.norm(xy - v, axis=1) - 0.047,
        np.zeros(2),
        loss="cauchy",
        f_scale=0.0008,
        bounds=(-0.006, 0.006),
    )
    inliers = abs(fit.fun) < 0.002
    if (
        not fit.success
        or inliers.sum() < 25
        or np.linalg.cond(fit.jac[inliers]) > 25
        or np.any(fit.active_mask)
    ):
        raise ValueError("spindle axis unresolved")
    return fit.x


def spindle_obstacle_points(spindle_pose: np.ndarray) -> np.ndarray:
    """Sample CAD surface points of the spindle nose and upright at an estimated pose.

    Fills the back/top of the spindle cylinder that is self-occluded from the head
    RGB-D camera without using any privileged simulator pose.
    """
    pose = np.asarray(spindle_pose, dtype=np.float64)
    angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    ws = np.linspace(-0.049, 0.0, 7)
    aa, ww = np.meshgrid(angles, ws, indexing="ij")
    nose = np.column_stack((0.047 * np.cos(aa).ravel(), 0.047 * np.sin(aa).ravel(), ww.ravel()))
    # Skewed spindle upright plate in spindle_fit_face CAD coordinates.
    rot_plate = np.array(
        [[-0.049604, -0.998769, 0.0], [0.0, 0.0, 1.0], [-0.998769, 0.049604, 0.0]],
        dtype=np.float64,
    )
    ctr_plate = np.array([-0.003596, -0.020936, -0.04888], dtype=np.float64)
    py = np.linspace(-0.064, 0.064, 9)
    pz = np.linspace(-0.072, 0.072, 10)
    yy, zz = np.meshgrid(py, pz, indexing="ij")
    plates = []
    for px in (-0.007, 0.007):
        local_p = np.column_stack((np.full(yy.size, px), yy.ravel(), zz.ravel()))
        plates.append(local_p @ rot_plate.T + ctr_plate)
    # Central pin (r=5.12 mm, tip at w=+30 mm) and upper short pins ([+-19, +21.64], w=+6 mm),
    # which are too thin for stereo RGB-D to resolve reliably during transit planning.
    pin_ang = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    pin_w = np.linspace(0.002, 0.032, 6)
    pa, pw = np.meshgrid(pin_ang, pin_w, indexing="ij")
    central_pin = np.column_stack(
        (0.006 * np.cos(pa).ravel(), 0.006 * np.sin(pa).ravel(), pw.ravel())
    )
    short_pins = []
    sp_ang = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    sp_w = np.linspace(0.002, 0.007, 2)
    sa, sw = np.meshgrid(sp_ang, sp_w, indexing="ij")
    for sx in (-0.019, 0.019):
        short_pins.append(
            np.column_stack(
                (
                    sx + 0.0045 * np.cos(sa).ravel(),
                    0.02164 + 0.0045 * np.sin(sa).ravel(),
                    sw.ravel(),
                )
            )
        )
    local_all = np.vstack([nose, central_pin, *short_pins, *plates])
    return local_all @ pose[:3, :3].T + pose[:3, 3]
