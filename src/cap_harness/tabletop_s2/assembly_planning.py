"""Fixed-base grasp, verification, and joint assembly planning primitives.

All arguments are observed poses or robot encoders; no simulator ground truth is read.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from cap_harness.tabletop_s2.codec import JAW_STROKE_M

from .gripper_clearance import GripperClearance
from .rotary_planner import CLOCKS, Candidate, _Preview
from .rotary_planner import _as_plan as _legacy_plan
from .rotary_vision import HALF_HEIGHT_M, horizontal_pose

GRAVITY_MPS2 = 9.81
DEFAULT_PART_MASS_KG = 0.55
DEFAULT_JAW_STROKE_MM = 7.775


def _as_plan(candidate):
    # Phase 2 angles are disk-relative feed and tilt, not world yaw/table turn.
    result = _legacy_plan(candidate)
    result.pop("yaw_deg")
    result.pop("turn_deg")
    if candidate.pregrasp_seed is not None:
        result["pregrasp_seed"] = list(candidate.pregrasp_seed)
    return result


def offset(t: np.ndarray, direction: np.ndarray, distance: float) -> np.ndarray:
    result = t.copy()
    result[:3, 3] += direction * distance
    return result


def seat_pose(face: np.ndarray, branch: str) -> np.ndarray:
    if branch not in CLOCKS:
        raise ValueError("unknown seat branch")
    return face @ horizontal_pose([0.0, 0.0, HALF_HEIGHT_M], CLOCKS[branch])


def grip_transform(feed: float, tilt: float, height: float) -> np.ndarray:
    """Workpiece_T_TCP. TCP is the pad waist, with +Z along the open mouth."""
    a, t = np.radians([feed, tilt])
    d = np.array([np.cos(a), np.sin(a), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(up, d)
    z = np.cos(t) * d - np.sin(t) * up
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    pose[2, 3] = height
    return pose


def _rigid_desk_height(tilt_deg: float) -> float:
    """TCP height in workpiece frame leaving 4.5 mm under the lowest open pad corner."""
    t = np.radians(tilt_deg)
    return 0.015 * np.cos(t) + 0.025 * np.sin(t) + 0.0045 - HALF_HEIGHT_M


def _backplate_gap(disk: np.ndarray, grip: np.ndarray) -> float:
    """Vertical clearance over the horizontal plane through the observed disk bottom.

    The two open jaw_back boxes span x up to +/-60 mm, y up to +/-15 mm,
    and z from -70 to +25 mm in TCP coordinates. Closing moves both plates
    inward, so the lowest corner of the pair occurs at full opening.
    """
    x, y, z = grip[2, :3]
    lowest = grip[2, 3] - 0.060 * abs(x) - 0.015 * abs(y) + min(-0.070 * z, 0.025 * z)
    return float(lowest - disk[2, 3] + HALF_HEIGHT_M)


GRIP_CENTERS_DEG = (176.88, -3.12)


def _broad_sector(feed):
    return any(abs((feed - c + 180) % 360 - 180) <= 20.0 + 1e-8 for c in GRIP_CENTERS_DEG)


def feed_angles():
    for delta in (-10, 5, 10, 0, -20, 20, -15, -5, 15):
        for center in GRIP_CENTERS_DEG:
            yield center + delta


def _support_offset(disk: np.ndarray, table_z_m: float | None) -> float:
    """Fuse the RGB-D support ring with the bottom inferred from the part fit.

    Both estimates share hand-eye error. Limit the influence of a low ring
    to half a millimetre and ignore low outliers beyond 2 mm. If the ring
    is unexpectedly high, use that higher obstacle instead of averaging.
    """
    if table_z_m is None:
        return 0.0
    delta = float(table_z_m) - (disk[2, 3] - HALF_HEIGHT_M)
    if not np.isfinite(delta):
        raise ValueError("invalid support height")
    if abs(delta) > 0.002:
        return max(0.0, delta)
    return max(-0.0005, 0.5 * delta)


def wide_grasps(
    disk: np.ndarray,
    *,
    tilts: tuple[float, ...] = (8.0, 10.0, 12.0, 16.0, 18.0),
    feeds: tuple[float, ...] | None = None,
    table_z_m: float | None = None,
):
    support = _support_offset(disk, table_z_m)
    feed_list = tuple(feed_angles()) if feeds is None else tuple(feeds)
    for tilt in tilts:
        height = _rigid_desk_height(tilt)
        for feed in feed_list:
            rel = grip_transform(feed, tilt, height)
            # Leave an extra 2 mm at the rear carriage for hand-eye error
            # and movement while the two pads centre the disk.
            rel[:2, 3] -= 0.002 * rel[:2, 2]
            # The SDF fit can tilt the disk normal. A height in the disk frame
            # alone then leaves too little clearance at one end of the jaw.
            gap = _backplate_gap(disk, disk @ rel)
            if gap - support < 0.004:
                if disk[2, 2] < 0.99 or support > 0.004:
                    continue
                rel[2, 3] += (0.0045 + max(0.0, support) - gap) / disk[2, 2]
            yield float(feed), float(tilt), disk @ rel, np.linalg.inv(rel)


def slide_options(
    disk: np.ndarray,
    feed: float,
    tilt: float,
    grip: np.ndarray,
    attachment: np.ndarray,
):
    up = disk[:3, 2]
    direction = grip[:3, 2] - up * (up @ grip[:3, 2])
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        return
    direction = direction / norm
    # A long diagonal brings the rear carriages down across the fins.
    # Keep a short near-vertical entry available for low-pitch approaches.
    advance = 3 if tilt < 6 else 7 if tilt < 14 else 35
    for dx, dz in ((advance, 55), (advance, 45), (max(1, advance // 2), 60), (2, 50)):
        hover = offset(offset(grip, direction, dx / 1000.0), up, dz / 1000.0)
        yield (
            (dx, dz),
            Candidate(
                feed,
                "pick",
                tilt,
                {
                    "pregrasp": offset(hover, up, 0.145),
                    "hover": hover,
                    "grasp": grip,
                    "breakaway": offset(grip, up, 0.027),
                    "lift": offset(grip, up, 0.115),
                },
                attachment,
            ),
        )


def _pick_previews(adapter, scene, disk, options, rejected, *, spindle=None, after_retreat=None):
    start = adapter.encoder_qpos()
    empty = _Preview(adapter, start, scene)
    held = _Preview(adapter, start, scene, disk)
    if after_retreat is not None:
        # The scene was captured before moving. Mask the arm in that frame,
        # then seed the next motion from the predicted open-jaw retreat.
        start = after_retreat.copy()
    clearance = GripperClearance(adapter.native_env.model)
    model = adapter.native_env.model
    closed_jaws = []
    for name, value in (
        ("piston_travel", DEFAULT_JAW_STROKE_MM / 1000.0),
        ("pneumatic_slide_negative", 0.5 * DEFAULT_JAW_STROKE_MM / 1000.0),
        ("pneumatic_slide_positive", 0.5 * DEFAULT_JAW_STROKE_MM / 1000.0),
    ):
        try:
            closed_jaws.append((int(model.joint(name).qposadr[0]), value))
        except Exception:
            pass
    # Several desk turns share exactly the same first approach and lift.
    # Cache failures only within this observation, before any arm motion.
    failed_paths = {}
    for meta, candidate in options:
        key = (
            candidate.tcp_from_disk.tobytes(),
            candidate.pregrasp_seed,
            *(p.tobytes() for p in candidate.targets.values()),
        )
        if key in failed_paths:
            rejected[failed_paths[key]] += 1
            continue
        if spindle is not None and not clearance.clear_spindle(candidate, spindle, 0.0025):
            rejected["regrasp:spindle_clearance"] += 1
            continue
        if not clearance.clear(candidate):
            rejected["grasp:hand_part_clearance"] += 1
            continue
        empty.public_qpos[:] = start
        reason = empty.check(candidate, ("pregrasp", "hover", "grasp"), holding=False)
        if not reason:
            held.public_qpos[:] = empty.public_qpos
            for adr, value in closed_jaws:
                held.public_qpos[adr] = value
            reason = held.check(candidate, ("breakaway", "lift"), holding=True)
        if reason:
            failed_paths[key] = reason
            rejected[reason] += 1
            continue
        yield meta, candidate, held


def _spindle_plan(
    face: np.ndarray, attachment: np.ndarray, branch: str = "B1", standoff: float = 0.095
) -> Candidate:
    if branch != "B1":
        raise ValueError("spindle requires B1")
    seat = seat_pose(face, branch) @ np.linalg.inv(attachment)
    normal = face[:3, 2]
    return Candidate(
        0.0,
        branch,
        0.0,
        {
            "transfer": offset(seat, normal, standoff),
            "above_pins": offset(seat, normal, 0.045),
            "seat": seat,
        },
        attachment,
    )


def _rotary_plan(
    face: np.ndarray, attachment: np.ndarray, branch: str, height: float = 0.16
) -> Candidate:
    seat = seat_pose(face, branch) @ np.linalg.inv(attachment)
    return Candidate(
        0.0,
        branch,
        0.0,
        {
            "transfer": offset(seat, face[:3, 2], height),
            "above_pins": offset(seat, face[:3, 2], 0.034),
            "seat": seat,
        },
        attachment,
    )


def _regrasps(disk: np.ndarray):
    up = disk[:3, 2]
    for feed in feed_angles():
        rel = grip_transform(feed, 0.0, 0.0038)
        grip = disk @ rel
        yield (
            (0, 0),
            Candidate(
                feed,
                "regrasp",
                0.0,
                {
                    "pregrasp": offset(grip, up, 0.095),
                    "hover": offset(grip, up, 0.045),
                    "grasp": grip,
                    "breakaway": offset(grip, up, 0.030),
                    "lift": offset(grip, up, 0.09),
                },
                np.linalg.inv(rel),
            ),
        )


def _screen_grips(preview, disk: np.ndarray, spindle: np.ndarray | None):
    """Cheap fixed-base IK filter. Full path checks are repeated after release."""
    for meta, grip in _regrasps(disk):
        q = preview.solve_10dof(grip.targets["grasp"])
        if q is None:
            continue
        if spindle is not None:
            insertion = _spindle_plan(spindle, grip.tcp_from_disk)
            q_above = preview.solve_10dof(insertion.targets["above_pins"], q)
            if q_above is None:
                q_above = preview.solve_10dof(insertion.targets["above_pins"])
            if q_above is None or preview.solve_10dof(insertion.targets["seat"], q_above) is None:
                continue
        yield (meta, "B1"), grip


def _endpoint(preview, target, *, contact=False):
    """Collision screen alternative postures. Transit still validates the whole path."""
    for q in preview.branch_solutions(target):
        if preview.planner.valid(q) and not preview.planner.collides(
            q, preview.public_qpos, holding=False, contact_phase=contact
        ):
            return q
    return None


def _entry_reachable(preview, spindle, attachment):
    return _approach_reachable(preview, _spindle_plan(spindle, attachment))


def _approach_reachable(preview, entry):
    for q in preview.branch_solutions(entry.targets["above_pins"]):
        if preview.planner.collides(q, preview.public_qpos, holding=False, contact_phase=True):
            continue
        if preview._branch_solver.solve(entry.targets["seat"], q) is not None:
            return True
    return False


def _alternate_grips(preview, disk, spindle):
    """Try different elbow postures when the default IK seed failed."""
    for meta, grip in _regrasps(disk):
        if _endpoint(preview, grip.targets["grasp"], contact=True) is None:
            continue
        if _endpoint(preview, grip.targets["pregrasp"]) is None:
            continue
        if _entry_reachable(preview, spindle, grip.tcp_from_disk):
            yield (meta, "B1"), grip


def _seeded_regrasps(preview, disk, spindle):
    """Work backwards to a pregrasp on the same IK branch as the contact.

    The transfer is still planned from the measured start by the normal
    driver. An endpoint seed cannot authorize a jump on a contact stroke.
    """
    from .branch_ik import BranchIK

    solver = BranchIK(preview.ad.native_env.model, preview.public_qpos)
    clearance = GripperClearance(preview.ad.native_env.model)
    up = disk[:3, 2]
    checked = 0
    for tilt in (0.0, 6.0, 12.0):
        height = 0.0038 + 0.025 * np.sin(np.radians(tilt))
        for feed in (196.88, 191.88, 186.88, 181.88, 176.88, 171.88, 166.88, 161.88, 156.88):
            rel = grip_transform(feed, tilt, height)
            grip = disk @ rel
            att = np.linalg.inv(rel)
            hover = offset(grip, up, 0.045)
            pre = offset(grip, up, 0.075)
            probe = Candidate(
                feed,
                "regrasp",
                tilt,
                {
                    "pregrasp": pre,
                    "hover": hover,
                    "grasp": grip,
                    "breakaway": offset(grip, up, 0.030),
                    "lift": offset(grip, up, 0.090),
                },
                att,
            )
            if not clearance.clear(probe) or not clearance.clear_spindle(probe, spindle, 0.0025):
                continue
            if not _entry_reachable(preview, spindle, att):
                continue
            seeds = []
            for q in solver.solutions(grip, preview.current_10dof()):
                if preview.planner.collides(
                    q, preview.public_qpos, holding=False, contact_phase=True
                ):
                    continue
                q_hover = solver.solve(hover, q)
                if q_hover is None:
                    continue
                seed = solver.solve(pre, q_hover)
                if seed is None or any(np.max(abs(seed - old)) < 0.12 for old in seeds):
                    continue
                if preview.planner.collides(seed, preview.public_qpos, holding=False):
                    continue
                seeds.append(seed)
                yield (
                    (None, "B1"),
                    Candidate(
                        feed,
                        "regrasp",
                        tilt,
                        probe.targets,
                        att,
                        pregrasp_seed=tuple(map(float, seed)),
                    ),
                )
                checked += 1
                if checked >= 16:
                    return
                if len(seeds) == 2:
                    break


def _desk_spots(desk, rotary=None, spindle=None):
    """Original desk footprint first, then clear shifted tabletop spots away from torso/fixtures."""
    origin = np.asarray(desk[:3, 3], dtype=float)
    yield origin
    if rotary is None or spindle is None:
        return
    r_xy = np.asarray(rotary[:2, 3], dtype=float)
    s_xy = np.asarray(spindle[:2, 3], dtype=float)
    for dx, dy in (
        (0.04, -0.05),
        (0.04, 0.0),
        (0.08, 0.10),
        (0.04, 0.10),
        (0.08, -0.05),
        (0.08, 0.0),
        (0.04, 0.05),
        (-0.04, 0.05),
        (0.0, -0.05),
        (-0.03, -0.04),
    ):
        pt = origin + np.array([dx, dy, 0.0])
        if (
            0.48 <= pt[0] <= 0.72
            and -0.22 <= pt[1] <= 0.12
            and np.linalg.norm(pt[:2] - r_xy) >= 0.135
            and np.linalg.norm(pt[:2] - s_xy) >= 0.175
        ):
            yield pt


def _switch_poses(desk, rotary=None, spindle=None):
    """Use the vacated casting footprint (and clear shifted spots if needed) to switch sectors."""
    if desk is None or desk[2, 2] < 0.99:
        return
    for spot in _desk_spots(desk, rotary, spindle):
        for heading in (-5, -10, 0, -15, -25, 10):
            for first, second, delta in ((16.88, 156.88, -140), (-23.12, 196.88, 0)):
                pose = horizontal_pose(spot, heading + delta - first)
                for tilt in (16.0, 20.0):
                    yield pose, first, second, tilt


def _switch_options(preview, disk, spindle, desk, rejected):
    """Connect a rotary pick to a different grasp on the original desk footprint."""
    if desk is None:
        return
    clearance = GripperClearance(preview.ad.native_env.model)
    tested = {}
    up = disk[:3, 2]
    for pose, feed, next_feed, tilt in _switch_poses(desk, disk, spindle):
        key = feed, tilt
        if key not in tested:
            # Keep the first attachment high enough for both the chuck and the desk.
            _, _, _, att = next(wide_grasps(pose, tilts=(tilt,), feeds=(feed,)))
            tip = disk @ np.linalg.inv(att)
            pick = Candidate(
                feed,
                "regrasp",
                tilt,
                {
                    "pregrasp": offset(tip, up, 0.095),
                    "hover": offset(tip, up, 0.045),
                    "grasp": tip,
                    "breakaway": offset(tip, up, 0.030),
                    "lift": offset(tip, up, 0.090),
                },
                att,
            )
            if (
                not clearance.clear(pick)
                or not clearance.clear_spindle(pick, spindle, 0.0025)
                or _endpoint(preview, tip, contact=True) is None
                or _endpoint(preview, pick.targets["pregrasp"]) is None
            ):
                rejected["switch:rotary_pick"] += 1
                tested[key] = None
            else:
                tested[key] = pick
        pick = tested[key]
        if pick is None:
            continue
        mid = _desk_transfer(pose, pick.tcp_from_disk)
        if (
            _backplate_gap(pose, mid.targets["seat"]) < 0.004
            or not clearance.clear_spindle(mid, spindle, 0.005)
            or _endpoint(preview, mid.targets["seat"], contact=True) is None
            or _endpoint(preview, mid.targets["transfer"]) is None
        ):
            rejected["switch:placement"] += 1
            continue
        for next_grip in wide_grasps(pose, tilts=(16.0, 18.0, 8.0), feeds=(next_feed,)):
            if _endpoint(preview, next_grip[2], contact=True) is None:
                rejected["switch:second_pick"] += 1
                continue
            if not _entry_reachable(preview, spindle, next_grip[3]):
                rejected["switch:spindle_entry"] += 1
                continue
            yield (pose, mid, next_grip), pick


def _downstream(preview, rotary, spindle, desk, rejected):
    """Keep direct paths first. Report separate counts for each kind of route."""
    counts = {
        b: sum(1 for _ in _screen_grips(preview, seat_pose(rotary, b), spindle)) for b in CLOCKS
    }
    if any(counts.values()) or spindle is None:
        return counts, "direct"
    counts = {
        b: int(next(_alternate_grips(preview, seat_pose(rotary, b), spindle), None) is not None)
        for b in CLOCKS
    }
    if any(counts.values()) or desk is None:
        return counts, "alternate"
    counts = {
        b: int(
            next(_switch_options(preview, seat_pose(rotary, b), spindle, desk, rejected), None)
            is not None
        )
        for b in CLOCKS
    }
    return counts, "desk_switch"


def _spindle_route(held, spindle, att, rejected):
    lifted = held.public_qpos.copy()
    for distance in (0.095, 0.075, 0.125, 0.145, 0.060):
        held.public_qpos[:] = lifted
        entry = _spindle_plan(spindle, att, standoff=distance)
        failure = _screen_transfer(held, entry)
        if not failure:
            return entry
        rejected["entry:" + failure] += 1
    return None


def _desk_spindle_pick(adapter, scene, observed, disk, spindle, options, rejected, after=None):
    """Check a new desk pick, breakaway, lift and B1 insertion as one plan."""

    def slides():
        for feed, tilt, tip, att in options:
            for slide, pick in slide_options(disk, feed, tilt, tip, att):
                yield (feed, tilt, slide), pick

    for (feed, tilt, slide), pick, held in _pick_previews(
        adapter, scene, observed, slides(), rejected, spindle=spindle, after_retreat=after
    ):
        entry = _spindle_route(held, spindle, pick.tcp_from_disk, rejected)
        if entry is not None:
            return {
                **_as_plan(pick),
                "feed_deg": feed,
                "tilt_deg": tilt,
                "slide_mm": list(slide),
                "insertion": _as_plan(entry),
                "spindle_branch": "B1",
            }
    return None


def _regrasp_switch(adapter, scene, preview, disk, spindle, desk, rejected):
    options = _switch_options(preview, disk, spindle, desk, rejected)
    start = adapter.encoder_qpos()
    for (pose, mid, option), grip, held in _pick_previews(
        adapter, scene, disk, options, rejected, spindle=spindle
    ):
        failure = _screen_transfer(held, mid)
        if failure:
            rejected["switch:" + failure] += 1
            continue
        released = _Preview(adapter, start, scene, disk)
        released.public_qpos[released.indices] = held.public_qpos[held.indices]
        failure = released.check(mid, ("withdraw",), holding=False)
        if failure:
            rejected["switch:" + failure] += 1
            continue
        second = _desk_spindle_pick(
            adapter, scene, disk, pose, spindle, [option], rejected, released.public_qpos
        )
        if second:
            return {
                **_as_plan(grip),
                "feed_deg": grip.yaw_deg,
                "spindle_branch": "B1",
                "desk_switch": {"placement": _as_plan(mid), "second": second},
                "rejected": dict(rejected),
            }
    return None


def _screen_transfer(preview, candidate: Candidate):
    return preview.check(candidate, ("transfer", "above_pins", "seat"), holding=True)


def _rotary_route(
    held,
    lifted,
    rotary,
    attachment,
    branch,
    clearance,
    spindle,
    rejected,
    heights=(0.16, 0.12, 0.09),
    *,
    allow_coupled: bool = False,
):
    """Retry a blocked high waypoint at the same heights used after a real lift."""
    for height in heights:
        pair = _rotary_plan(rotary, attachment, branch, height)
        if clearance is not None and not clearance.clear_spindle(pair, spindle):
            rejected["rotary:spindle_clearance"] += 1
            continue
        held.public_qpos[:] = lifted
        reason = _screen_transfer(held, pair)
        if not reason:
            return pair
        if (
            allow_coupled
            and reason in {
                "above_pins:insufficient_joint_margin",
                "seat:insufficient_joint_margin",
            }
            and hasattr(held, "prefer_coupled_transfer")
        ):
            held.public_qpos[:] = lifted
            held.prefer_coupled_transfer = True
            try:
                coupled_reason = _screen_transfer(held, pair)
            finally:
                held.prefer_coupled_transfer = False
            if not coupled_reason:
                return pair
        rejected[reason] += 1
        if reason not in {
            "transfer:goal_ik_failed",
            "transfer:goal_in_collision",
            "above_pins:insufficient_joint_margin",
            "seat:insufficient_joint_margin",
        }:
            break
    return None


def compute_grasp_candidates(
    adapter,
    scene: np.ndarray,
    disk: np.ndarray,
    *,
    rotary: np.ndarray | None = None,
    spindle: np.ndarray | None = None,
    max_candidates: int = 8,
    preferred_grasp: tuple[float, float] | None = None,
    table_z_m: float | None = None,
) -> dict[str, Any]:
    """Compute and rank feasible wide-face slide_back_down grasp candidates."""
    rejected: Counter[str] = Counter()
    regrasp_counts: dict[str, int] = {}
    base_preview = _Preview(adapter, adapter.encoder_qpos(), scene)
    clearance = None
    mode = "direct"
    if spindle is not None and rotary is None and preferred_grasp is not None:
        feed, tilt = preferred_grasp
        if not _broad_sector(feed) or tilt not in (8.0, 16.0, 18.0):
            return {"ok": False, "reason": "invalid_switch_grasp", "candidates": []}
        options = wide_grasps(disk, tilts=(tilt,), feeds=(feed,), table_z_m=table_z_m)
        best = _desk_spindle_pick(adapter, scene, disk, disk, spindle, options, rejected)
        if best is None:
            return {
                "ok": False,
                "reason": "no_desk_spindle_path",
                "candidates": [],
                "rejected": dict(rejected),
            }
        return {"ok": True, "best": best, "candidates": [best], "rejected": dict(rejected)}
    if rotary is not None and spindle is not None:
        clearance = GripperClearance(adapter.native_env.model)
        regrasp_counts, mode = _downstream(base_preview, rotary, spindle, disk, rejected)

    if regrasp_counts and not any(regrasp_counts.values()):
        return {
            "ok": False,
            "reason": "no_downstream_regrasp_ik",
            "regrasp_ik_counts": regrasp_counts,
            "candidates": [],
            "rejected": dict(rejected),
        }

    branch_order = (
        sorted(CLOCKS, key=lambda b: regrasp_counts.get(b, 0), reverse=True)
        if regrasp_counts
        else list(CLOCKS)
    )

    # Fast 10-DoF IK pre-screen per (feed, tilt) before running RRT on slide variants.
    def screened_options():
        grasps = list(wide_grasps(disk, table_z_m=table_z_m))
        if preferred_grasp is not None:
            # Recompute the geometry at the new observation, never reuse a
            # predicted contact pose. The hint can only reorder legal grasps.
            grasps.sort(key=lambda item: item[:2] != preferred_grasp)
        for feed, tilt, grip, att in grasps:
            q_grasp = (
                base_preview.solve_10dof(grip)
                if mode == "direct"
                else _endpoint(base_preview, grip, contact=True)
            )
            if q_grasp is None:
                rejected["grasp:ik_prescreen_failed"] += 1
                continue
            if rotary is not None:
                rot_ok = False
                for branch in branch_order:
                    rc = _rotary_plan(rotary, att, branch)
                    if regrasp_counts and not regrasp_counts[branch]:
                        continue
                    if clearance and not clearance.clear_spindle(rc, spindle):
                        rejected["rotary:spindle_clearance"] += 1
                        continue
                    if mode != "direct":
                        if _approach_reachable(base_preview, rc):
                            rot_ok = True
                            break
                        continue
                    q_above = base_preview.solve_10dof(rc.targets["above_pins"], q_grasp)
                    if q_above is None and preferred_grasp is not None:
                        q_above = base_preview.solve_10dof(rc.targets["above_pins"])
                    if (
                        q_above is not None
                        and base_preview.solve_10dof(rc.targets["seat"], q_above) is not None
                    ):
                        rot_ok = True
                        break
                if not rot_ok:
                    rejected["rotary:ik_prescreen_failed"] += 1
                    continue
            for slide_mm, cand in slide_options(disk, feed, tilt, grip, att):
                if (feed, tilt) in seen_feeds:
                    break
                yield (feed, tilt, slide_mm), cand

    found: list[dict[str, Any]] = []
    seen_feeds: set[tuple[float, float]] = set()

    def lifted_options():
        # Preserve the larger free-space margin when any high transfer works.
        # Each stored configuration belongs to this observation only.
        retries = []
        for meta, pick, held in _pick_previews(
            adapter,
            scene,
            disk,
            screened_options(),
            rejected,
            spindle=spindle if preferred_grasp is not None or mode != "direct" else None,
        ):
            if meta[:2] in seen_feeds:
                continue
            seen_feeds.add(meta[:2])
            lifted = held.public_qpos.copy()
            # Keep the normal direct delivery first. Alternative wrist goals
            # are useful for recovery but can change the attachment at lift.
            held.retry_goal_collision = mode != "direct" or preferred_grasp is not None
            yield meta, pick, held, lifted, (0.16,)
            if not found and len(retries) < 6:
                retries.append((meta, pick, held, lifted))
        if not found:
            for option in retries:
                option[2].retry_goal_collision = True
                yield *option, (0.12, 0.09)

    for (feed, tilt, slide_mm), pick, held, lifted, heights in lifted_options():
        feasible_branches: list[str] = []
        routes = {}
        if rotary is not None:
            for branch in branch_order:
                if regrasp_counts and not regrasp_counts[branch]:
                    continue
                pair = _rotary_route(
                    held,
                    lifted,
                    rotary,
                    pick.tcp_from_disk,
                    branch,
                    clearance,
                    spindle,
                    rejected,
                    heights,
                    allow_coupled=preferred_grasp is not None,
                )
                if pair is not None:
                    feasible_branches.append(branch)
                    routes[branch] = _as_plan(pair)
            if not feasible_branches:
                continue
        downstream_score = (
            max((regrasp_counts.get(b, 0) for b in feasible_branches), default=0)
            if regrasp_counts
            else len(feasible_branches)
        )
        # Prefer higher downstream feasibility, wider slide clearance, and level/moderate tilt.
        score = float(downstream_score * 100.0 + slide_mm[0] - 0.5 * abs(tilt))
        entry = {
            **_as_plan(pick),
            "feed_deg": float(feed),
            "tilt_deg": float(tilt),
            "slide_mm": [int(slide_mm[0]), int(slide_mm[1])],
            "downstream": mode,
            "feasible_rotary_branches": feasible_branches,
            "rotary_routes": routes,
            "score": round(score, 3),
        }
        found.append(entry)
        if len(found) >= max(1, int(max_candidates)):
            break

    found.sort(key=lambda item: item["score"], reverse=True)
    if not found:
        return {
            "ok": False,
            "reason": "no_feasible_grasp_candidates",
            "candidates": [],
            "rejected": dict(rejected),
        }
    return {
        "ok": True,
        "candidates": found,
        "best": found[0],
        "regrasp_ik_counts": regrasp_counts,
        "rejected": dict(rejected),
    }


def plan_slide_back_down(
    adapter,
    scene: np.ndarray,
    disk: np.ndarray,
    *,
    table_z_m: float | None = None,
    feed_deg: float | None = None,
    tilt_deg: float | None = None,
    rotary: np.ndarray | None = None,
) -> dict[str, Any]:
    """Plan a collision-checked slide_back_down pick trajectory."""
    if feed_deg is not None and not _broad_sector(float(feed_deg)):
        return {"ok": False, "reason": "outside_broad_sector"}
    rejected: Counter[str] = Counter()
    tilts = (float(tilt_deg),) if tilt_deg is not None else (8.0, 10.0, 12.0, 16.0, 18.0)
    feeds = (float(feed_deg),) if feed_deg is not None else None
    base_preview = _Preview(adapter, adapter.encoder_qpos(), scene)

    def screened_options():
        for feed, tilt, grip, att in wide_grasps(
            disk, tilts=tilts, feeds=feeds, table_z_m=table_z_m
        ):
            q_grasp = base_preview.solve_10dof(grip)
            if q_grasp is None:
                rejected["grasp:ik_prescreen_failed"] += 1
                continue
            for slide_mm, cand in slide_options(disk, feed, tilt, grip, att):
                yield (feed, tilt, slide_mm), cand

    for (feed, tilt, slide_mm), pick, held in _pick_previews(
        adapter, scene, disk, screened_options(), rejected
    ):
        if rotary is not None:
            lifted = held.public_qpos.copy()
            for branch in CLOCKS:
                held.public_qpos[:] = lifted
                candidate = _rotary_plan(rotary, pick.tcp_from_disk, branch)
                reason = _screen_transfer(held, candidate)
                if not reason:
                    break
                rejected[reason] += 1
            else:
                continue
        return {
            **_as_plan(pick),
            "feed_deg": float(feed),
            "tilt_deg": float(tilt),
            "slide_mm": [int(slide_mm[0]), int(slide_mm[1])],
            "rejected": dict(rejected),
        }
    return {"ok": False, "reason": "no_feasible_slide", "rejected": dict(rejected)}


def plan_pick(adapter, scene, disk, rotary=None):
    """Backward-compatible alias for plan_slide_back_down."""
    return plan_slide_back_down(adapter, scene, disk, rotary=rotary)


def wrist_wrench_in_base(adapter) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate wrist 6-axis F/T reading into base_link using encoder FK of sixforce_distal_face."""
    import mujoco

    plant = adapter.native_env
    wrench = adapter.get_wrist_wrench()
    qpos = adapter.encoder_qpos()
    data = mujoco.MjData(plant.model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(plant.model, data)
    site_id = plant.model.site("sixforce_distal_face").id
    R = data.site_xmat[site_id].reshape(3, 3)
    pos = data.site_xpos[site_id].copy()
    force_world = R @ np.asarray(wrench["force_N"], dtype=np.float64)
    torque_world = R @ np.asarray(wrench["torque_Nm"], dtype=np.float64)
    return force_world, torque_world, pos


def verify_grasp_state(
    adapter,
    *,
    expected_mass_kg: float = DEFAULT_PART_MASS_KG,
    expected_stroke_mm: float = DEFAULT_JAW_STROKE_MM,
    mass_tol_N: float = 2.2,
    stroke_tol_mm: float = 2.5,
    tare_force_N: np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify part grasp from public gripper stroke and wrist F/T weight measurement."""
    state = adapter.get_robot_state()
    grip_open = float(state.gripper_positions["primary"])
    jaw_stroke_mm = (1.0 - grip_open) * JAW_STROKE_M * 1000.0
    stroke_error_mm = jaw_stroke_mm - float(expected_stroke_mm)
    # Reject fully open (< 1 mm) or fully closed without part (> 11.2 mm).
    stroke_ok = 1.0 <= jaw_stroke_mm <= 11.2 and abs(stroke_error_mm) <= float(stroke_tol_mm)

    force_world, torque_world, _ = wrist_wrench_in_base(adapter)
    expected_weight_N = float(expected_mass_kg) * GRAVITY_MPS2
    if not np.isfinite(np.r_[force_world, torque_world]).all():
        return {"ok": False, "held": False, "reason": "invalid_wrench"}
    measured_weight_N = None
    weight_ok = False
    if tare_force_N is not None:
        tare = np.asarray(tare_force_N, dtype=float)
        if tare.shape != (3,) or not np.isfinite(tare).all():
            return {"ok": False, "held": False, "reason": "invalid_tare"}
        # The S2 transducer reports the wrist force ON the tool. A lifted
        # part adds positive vertical load. A tabletop reaction subtracts it.
        delta = force_world - tare
        measured_weight_N = float(delta[2])
        weight_ok = abs(measured_weight_N - expected_weight_N) <= float(
            mass_tol_N
        ) and np.linalg.norm(delta[:2]) <= float(mass_tol_N)
    held = bool(stroke_ok and weight_ok)
    return {
        "ok": True,
        "held": held,
        "jaw_stroke_mm": round(jaw_stroke_mm, 3),
        "expected_stroke_mm": round(float(expected_stroke_mm), 3),
        "stroke_error_mm": round(stroke_error_mm, 3),
        "stroke_ok": bool(stroke_ok),
        "measured_weight_N": None if measured_weight_N is None else round(measured_weight_N, 3),
        "tare_required": tare_force_N is None,
        "expected_weight_N": round(expected_weight_N, 3),
        "weight_ok": bool(weight_ok),
        "force_world_N": [round(float(v), 3) for v in force_world],
        "torque_world_Nm": [round(float(v), 4) for v in torque_world],
    }


def plan_rotary_regrasp(
    adapter, scene: np.ndarray, disk: np.ndarray, spindle: np.ndarray, *, desk=None
) -> dict[str, Any]:
    """Require either a direct B1 insertion or a complete desk grasp switch."""
    rejected: Counter[str] = Counter()
    preview = _Preview(adapter, adapter.encoder_qpos(), scene)
    seen = set()
    for generate in (_screen_grips, _alternate_grips, _seeded_regrasps):
        candidates = (
            pair
            for pair in generate(preview, disk, spindle)
            if pair[1].pregrasp_seed is not None or pair[1].yaw_deg not in seen
        )
        for _, grip, held in _pick_previews(
            adapter, scene, disk, candidates, rejected, spindle=spindle
        ):
            seen.add(grip.yaw_deg)
            entry = _spindle_route(held, spindle, grip.tcp_from_disk, rejected)
            if entry is not None:
                return {
                    **_as_plan(grip),
                    "feed_deg": float(grip.yaw_deg),
                    "spindle_branch": "B1",
                    "insertion": _as_plan(entry),
                    "rejected": dict(rejected),
                }
    if desk is not None:
        result = _regrasp_switch(adapter, scene, preview, disk, spindle, desk, rejected)
        if result:
            return result
    return {"ok": False, "reason": "no_joint_regrasp_insertion", "rejected": dict(rejected)}


def plan_regrasp(adapter, scene, disk, spindle):
    """Backward-compatible alias for plan_rotary_regrasp."""
    return plan_rotary_regrasp(adapter, scene, disk, spindle)


def plan_transfer(
    adapter,
    scene: np.ndarray,
    tcp: np.ndarray,
    attachment: np.ndarray,
    face: np.ndarray,
    *,
    rotary: bool,
    spindle: np.ndarray | None = None,
    desk: np.ndarray | None = None,
    branch: str | None = None,
) -> dict[str, Any]:
    """Plan a 10-DoF collision-checked transfer to rotary (B1/B2) or spindle."""
    start = adapter.encoder_qpos()
    preview = _Preview(adapter, start, scene, tcp @ attachment)
    rejected: dict[str, str] = {}
    counts: dict[str, int] = {}
    if rotary:
        counts, mode = _downstream(preview, face, spindle, desk, Counter())
        ordered = [branch] if branch in CLOCKS else sorted(counts, key=counts.get, reverse=True)
        # A refreshed attachment can shift the descent onto a wrist limit.
        # Re-seed descent at intermediate heights before giving up on it.
        options = [
            _rotary_plan(face, attachment, b, h)
            for h in (0.16, 0.12, 0.09, 0.14, 0.105, 0.18)
            for b in ordered
        ]
    else:
        if branch not in (None, "B1"):
            return {"ok": False, "reason": "invalid_spindle_branch"}
        ordered = ["B1"]
        options = [
            _spindle_plan(face, attachment, branch=b, standoff=st)
            for st in (0.095, 0.075, 0.125, 0.145, 0.060)
            for b in ordered
        ]

    clearance = (
        GripperClearance(adapter.native_env.model) if rotary and spindle is not None else None
    )
    for pair in options:
        if clearance and not clearance.clear_spindle(pair, spindle, 0.005):
            rejected[pair.branch] = "spindle_clearance"
            continue
        if rotary and spindle is not None and not counts.get(pair.branch, 0):
            rejected[pair.branch] = "no_downstream_ik"
            continue
        preview.public_qpos[:] = start
        failure = _screen_transfer(preview, pair)
        if (
            rotary
            and failure in {
                "above_pins:insufficient_joint_margin",
                "seat:insufficient_joint_margin",
            }
            and hasattr(preview, "prefer_coupled_transfer")
        ):
            preview.public_qpos[:] = start
            preview.prefer_coupled_transfer = True
            try:
                coupled_failure = _screen_transfer(preview, pair)
            finally:
                preview.prefer_coupled_transfer = False
            if not coupled_failure:
                failure = None
        if not failure:
            return {
                **_as_plan(pair),
                "downstream": mode if rotary else "spindle",
                "regrasp_ik_counts": counts,
                "rejected": rejected,
            }
        rejected[pair.branch] = failure
    return {
        "ok": False,
        "reason": "transfer_infeasible",
        "rejected": rejected,
        "regrasp_ik_counts": counts,
    }


def plan_rotary_placement(
    adapter,
    scene: np.ndarray,
    tcp: np.ndarray,
    attachment: np.ndarray,
    rotary: np.ndarray,
    spindle: np.ndarray | None = None,
    desk: np.ndarray | None = None,
) -> dict[str, Any]:
    """Plan rotary placement choosing between B1 and B2 with downstream regrasp screening."""
    return plan_transfer(
        adapter, scene, tcp, attachment, rotary, rotary=True, spindle=spindle, desk=desk
    )


def plan_spindle_insertion(
    adapter,
    scene: np.ndarray,
    tcp: np.ndarray,
    attachment: np.ndarray,
    spindle: np.ndarray,
    *,
    branch: str | None = None,
) -> dict[str, Any]:
    """Plan horizontal spindle insertion from the current in-hand grasp."""
    return plan_transfer(adapter, scene, tcp, attachment, spindle, rotary=False, branch=branch)


def _turn_options(disk, rotary):
    """Split large wrist rotations between two picks on the same desk footprint."""
    rotations = []
    for branch in CLOCKS:
        delta = seat_pose(rotary, branch)[:3, :3] @ disk[:3, :3].T
        rotations.append(float(np.degrees(np.arctan2(delta[1, 0], delta[0, 0]))))
    # Test smaller turns first on ties. Include both directions at the wraparound.
    angles = [sign * size for size in (15, 30, 45, 60, 75, 90, 105, 120) for sign in (1, -1)]

    def cost(turn):
        residual = min(abs((yaw - turn + 180) % 360 - 180) for yaw in rotations)
        return max(abs(turn), residual), residual

    # A disk resting on the rigid desk will settle level. Do not rotate
    # the measured roll/pitch error into the commanded release attitude.
    yaw = float(np.degrees(np.arctan2(disk[1, 0], disk[0, 0])))
    # Also test turns that leave the opposite broad sector near the
    # forward reach boundary. Include the equivalent reverse rotation.
    for heading in (20.0, -160.0):
        turn = round((heading - yaw + 180) % 360 - 180, 3)
        if abs(turn) >= 10 and turn not in angles:
            angles.append(turn)
    for turn in sorted(angles, key=cost):
        yield turn, horizontal_pose(disk[:3, 3], yaw + turn)


def _desk_transfer(rotated, attachment):
    pose = rotated @ np.linalg.inv(attachment)
    up = rotated[:3, 2]
    return Candidate(
        0,
        "desk",
        0,
        {
            "transfer": offset(pose, up, 0.115),
            "above_pins": offset(pose, up, 0.018),
            "seat": pose,
            "withdraw": offset(pose, up, 0.065),
        },
        attachment,
    )


def _second_delivery(
    adapter,
    scene,
    rotated,
    released,
    options,
    rotary,
    spindle,
    branches,
    rejected,
    *,
    observed_disk=None,
):
    """Check the second slide, held lift and entire transfer from the retreat."""
    tried = set()

    def slides():
        for grasp in options:
            for slide, pick in slide_options(rotated, *grasp):
                if grasp[:2] in tried:
                    break
                yield (*grasp[:2], slide), pick

    released_clearance = GripperClearance(adapter.native_env.model)
    failures = Counter()
    try:
        for meta, pick, held in _pick_previews(
            adapter,
            scene,
            # Mask the casting where it was observed. The held check uses
            # the new attachment at the predicted second grasp.
            rotated if observed_disk is None else observed_disk,
            slides(),
            failures,
            spindle=spindle,
            after_retreat=released.public_qpos,
        ):
            tried.add(meta[:2])
            lifted = held.public_qpos.copy()
            for branch in branches:
                rc = _rotary_route(
                    held,
                    lifted,
                    rotary,
                    pick.tcp_from_disk,
                    branch,
                    released_clearance,
                    spindle,
                    failures,
                    allow_coupled=True,
                )
                if rc is not None:
                    return meta, pick, rc
    finally:
        rejected.update({"second:" + key: count for key, count in failures.items()})
    return None


def plan_desk_turn(adapter, scene, disk, rotary, spindle):
    """Preview a bounded intermediate turn and a second pick before moving."""
    if disk[2, 2] < 0.99:
        return {"ok": False, "reason": "desk_orientation_unconfirmed"}
    rejected = Counter()
    start = adapter.encoder_qpos()
    preview = _Preview(adapter, start, scene)
    clearance = GripperClearance(adapter.native_env.model)
    # The rotary entry only depends on the relative grasp. Do not solve
    # identical entry IK once per intermediate yaw.
    grips = list(wide_grasps(disk, tilts=(8.0, 12.0)))
    pickups = []
    deliveries = []

    counts, mode = _downstream(preview, rotary, spindle, disk, rejected)
    branches = [branch for branch in CLOCKS if counts[branch]]
    if not branches:
        return {"ok": False, "reason": "no_downstream_regrasp_ik"}

    def can_deliver(att):
        for branch in branches:
            placement = _rotary_plan(rotary, att, branch)
            if not clearance.clear_spindle(placement, spindle):
                continue
            if mode != "direct":
                if _approach_reachable(preview, placement):
                    return True
                continue
            above = preview.solve_10dof(placement.targets["above_pins"])
            if (
                above is not None
                and preview.solve_10dof(placement.targets["seat"], above) is not None
            ):
                return True
        return False

    alternative = mode != "direct"
    if alternative:
        grips.extend(wide_grasps(disk, tilts=(16.0, 18.0), feeds=(16.88, -23.12, 156.88, 196.88)))

    def desk_ik(grip):
        return _endpoint(preview, grip, contact=True) if alternative else preview.solve_10dof(grip)

    for feed, tilt, grip, att in grips:
        q = desk_ik(grip)
        if q is not None:
            pickups.append((feed, tilt, grip, att, q))
        if can_deliver(att):
            deliveries.append((feed, tilt, att))
    if not pickups or not deliveries:
        return {"ok": False, "reason": "no_pick_or_delivery_ik", "rejected": dict(rejected)}

    checked = set()

    def orientations():
        # Try moderate in-place turns first (rarely collide with torso), then
        # sector-switch poses on the original footprint and clear shifted spots.
        yield from _turn_options(disk, rotary)
        if alternative:
            for rotated, _, _, tilt in _switch_poses(disk, rotary, spindle):
                if tilt == 16.0:
                    rel = rotated[:3, :3] @ disk[:3, :3].T
                    yield float(np.degrees(np.arctan2(rel[1, 0], rel[0, 0]))), rotated
            yaw0 = float(np.degrees(np.arctan2(disk[1, 0], disk[0, 0])))
            for spot in list(_desk_spots(disk, rotary, spindle))[1:5]:
                for yaw2 in (-180.0, -150.0, -120.0, 150.0, 120.0, -90.0, 90.0, 0.0):
                    turn = round((yaw2 - yaw0 + 180.0) % 360.0 - 180.0, 3)
                    yield turn, horizontal_pose(spot, yaw2)

    def _has_margin(q):
        if q is None or not hasattr(preview, "arm_limits"):
            return True
        margin = np.minimum(q[:7] - preview.arm_limits[:, 0], preview.arm_limits[:, 1] - q[:7])
        return float(margin.min()) >= 0.005

    def options():
        for turn, rotated in orientations():
            spot_key = (
                round(float(rotated[0, 3]), 3),
                round(float(rotated[1, 3]), 3),
                round(float(turn), 2),
            )
            second = []
            for next_feed, next_tilt, prior_att in deliveries:
                _, _, next_grip, next_att = next(
                    wide_grasps(rotated, tilts=(next_tilt,), feeds=(next_feed,))
                )
                if desk_ik(next_grip) is None:
                    continue
                # Recheck a delivery if the backplate correction changed after the turn.
                if not np.array_equal(next_att, prior_att) and not can_deliver(next_att):
                    continue
                if not any(
                    clearance.clear(cand)
                    for _, cand in slide_options(rotated, next_feed, next_tilt, next_grip, next_att)
                ):
                    continue
                second.append((next_feed, next_tilt, next_grip, next_att))
                if len(second) >= 4:
                    break
            if not second:
                rejected["desk:second_grasp"] += 1
                continue
            for feed, tilt, grip, att, q in pickups:
                if sum(sk == spot_key for sk, _ in checked) >= 2:
                    break
                transfer = _desk_transfer(rotated, att)
                if _backplate_gap(rotated, transfer.targets["seat"]) < 0.004:
                    rejected["desk:backplate_clearance"] += 1
                    continue
                seat = transfer.targets["seat"]
                q_seat = None if alternative else preview.solve_10dof(seat, q)
                if q_seat is None:
                    q_seat = desk_ik(seat)
                if q_seat is None:
                    rejected["desk:first_placement"] += 1
                    continue
                if alternative and not _has_margin(q_seat):
                    rejected["desk:seat_margin"] += 1
                    continue
                if alternative and hasattr(preview, "branch_solutions"):
                    q_abv = _endpoint(preview, transfer.targets["above_pins"], contact=True)
                    if q_abv is None or not _has_margin(q_abv):
                        rejected["desk:above_pins_margin"] += 1
                        continue
                    if _endpoint(preview, transfer.targets["transfer"], contact=False) is None:
                        rejected["desk:transfer_endpoint"] += 1
                        continue
                if not clearance.clear_spindle(transfer, spindle):
                    rejected["desk:spindle_clearance"] += 1
                    continue
                for _, pick in slide_options(disk, feed, tilt, grip, att):
                    if len(checked) >= 8:
                        rejected["desk:joint_preview_budget"] += 1
                        return
                    if (spot_key, att.tobytes()) in checked:
                        break
                    yield (spot_key, turn, rotated, second, transfer), pick

    for meta, first, held in _pick_previews(
        adapter, scene, disk, options(), rejected, spindle=spindle
    ):
        spot_key, turn, rotated, second, transfer = meta
        key = (spot_key, first.tcp_from_disk.tobytes())
        checked.add(key)
        lifted_q = held.public_qpos.copy()
        held.retry_goal_collision = True
        reason = _screen_transfer(held, transfer)
        if reason in {
            "transfer:goal_in_collision",
            "transfer:goal_ik_failed",
            "above_pins:insufficient_joint_margin",
            "seat:insufficient_joint_margin",
        }:
            alt_transfer = Candidate(
                0,
                "desk",
                0,
                {**transfer.targets, "transfer": offset(transfer.targets["seat"], rotated[:3, 2], 0.15)},
                transfer.tcp_from_disk,
            )
            if clearance.clear_spindle(alt_transfer, spindle):
                held.public_qpos[:] = lifted_q
                alt_reason = _screen_transfer(held, alt_transfer)
                if not alt_reason:
                    transfer = alt_transfer
                    reason = None
        if reason:
            rejected[reason] += 1
            continue
        # Use the original observed robot mask and remove the original casting.
        # Rebuild the open-jaw state at the predicted release, then test retreat.
        released = _Preview(adapter, start, scene, disk)
        released.public_qpos[released.indices] = held.public_qpos[held.indices]
        reason = released.check(transfer, ("withdraw",), holding=False)
        if reason:
            rejected[reason] += 1
            continue
        delivery = _second_delivery(
            adapter,
            scene,
            rotated,
            released,
            second,
            rotary,
            spindle,
            branches,
            rejected,
            observed_disk=disk,
        )
        if delivery is None:
            rejected["desk:second_delivery"] += 1
            continue
        (next_feed, next_tilt, slide), pick, rc = delivery
        return {
            "ok": True,
            "first": _as_plan(first),
            "placement": _as_plan(transfer),
            "turn_deg": turn,
            "second": _as_plan(pick),
            "second_slide_mm": list(slide),
            "rotary": _as_plan(rc),
            "next_feed_deg": next_feed,
            "next_tilt_deg": next_tilt,
            "rejected": dict(rejected),
        }
    return {"ok": False, "reason": "no_desk_turn_path", "rejected": dict(rejected)}
