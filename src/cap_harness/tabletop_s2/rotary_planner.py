"""Observation-only grasp/rotary planning for a stationary S2 with open jaws."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

from cap_harness.errors import ErrorCode
from cap_harness.geometry import matrix_to_pose, matrix_to_quaternion_wxyz
from cap_harness.tabletop_s2.drivers import FixedRobotDrivers
from cap_harness.tabletop_s2.rotary_vision import HALF_HEIGHT_M, horizontal_pose
from cap_harness.tabletop_s2.transit_planner import JOINTS_10

CLOCKS = {"B1": 183.1216, "B2": 151.1216}
YAW_OFFSETS = (0, -10, -15, 15, -30, -40, -45, 30)
CONTACT_MARGIN_RAD = 0.005


def _above(pose, height):
    target = pose.copy()
    target[2, 3] += height
    return target


@dataclass(frozen=True)
class Candidate:
    yaw_deg: float
    branch: str
    turn_deg: float
    targets: dict[str, np.ndarray]
    tcp_from_disk: np.ndarray
    pregrasp_seed: tuple[float, ...] | None = None


def candidates(disk, rotary, points, box_z):
    """Pair each projected jaw center with both rigid, clocked seat transforms."""
    nominal = math.degrees(math.atan2(disk[1, 3], disk[0, 3])) + 60
    pairs = []
    for offset in YAW_OFFSETS:
        yaw = nominal + offset
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        axes = np.array([[c, s], [s, -c]])
        projections = points[:, :2] @ axes.T
        middle = np.percentile(projections, [1, 99], axis=0).mean(axis=0)
        xy = (middle - [0, 0.017]) @ axes
        grip = np.eye(4)
        grip[:3, 3] = [*xy, box_z + 0.010]
        grip[:3, :3] = Rotation.from_euler("xyz", [94, 0, yaw], degrees=True).as_matrix()
        carry = np.linalg.inv(grip) @ disk
        lift = _above(grip, 0.126)
        for branch, clock in CLOCKS.items():
            seated = rotary @ horizontal_pose([0, 0, HALF_HEIGHT_M], clock)
            seat = seated @ np.linalg.inv(carry)
            turn = seated[:3, :3] @ disk[:3, :3].T
            turn_deg = math.degrees(math.atan2(turn[1, 0], turn[0, 0]))
            travel_z = max(1.077, seat[2, 3] + 0.160, lift[2, 3])
            targets = {
                "pregrasp": _above(grip, 0.230),
                "hover": _above(grip, 0.032),
                "grasp": grip,
                "breakaway": _above(grip, 0.020),
                "lift": lift,
                "raise": _above(lift, travel_z - lift[2, 3]),
                "transfer": _above(seat, travel_z - seat[2, 3]),
                "above_pins": _above(seat, 0.034),
                "seat": seat,
            }
            pairs.append(Candidate(yaw, branch, turn_deg, targets, carry))
    # Prefer the established pick and small in-hand turns, then try new bearings.
    return sorted(pairs, key=lambda p: abs(p.yaw_deg - nominal) + 0.5 * abs(p.turn_deg))


class _Preview(FixedRobotDrivers):
    """Reuse driver IK, branch, RRT and clearance checks without issuing commands."""

    def __init__(self, adapter, encoders, scene, disk=None):
        super().__init__(adapter)
        model = adapter.native_env.model
        self.indices = [model.joint(name).qposadr[0] for name in JOINTS_10]
        self.arm_limits = np.array([model.joint(name).range for name in JOINTS_10[:7]])
        self.part = int(model.joint("workpiece_free").qposadr[0])
        self.public_qpos = encoders.copy()
        if disk is not None:
            self.set_payload(disk)
        # Mask the robot where it was observed, never at imagined future poses.
        self.planner.use_observed_scene(scene, self.public_qpos, holding=disk is not None)

    def set_payload(self, pose):
        self.public_qpos[self.part : self.part + 3] = pose[:3, 3]
        self.public_qpos[self.part + 3 : self.part + 7] = matrix_to_quaternion_wxyz(pose[:3, :3])

    def current_10dof(self):
        return self.public_qpos[self.indices].copy()

    def execute(self, waypoints):
        if len(waypoints) > self.max_steps:
            return self._fail(
                ErrorCode.PLANNING_FAILED, "step_budget_exceeded", "Preview exceeds motion budget"
            )
        self.public_qpos[self.indices] = waypoints[-1]
        return True

    def check(self, candidate, stages, *, holding):
        for stage in stages:
            target = candidate.targets[stage]
            if holding:
                self.set_payload(self.current_tcp() @ candidate.tcp_from_disk)
            if stage in ("pregrasp", "transfer"):
                self.max_steps = 180
                self.transit_seed = candidate.pregrasp_seed if stage == "pregrasp" else None
                ok = self.transit(target, holding=holding)
            else:
                self.max_steps = 120
                ok = self.move_line_10dof(
                    target,
                    holding=holding,
                    check_clearance=stage not in ("grasp", "breakaway", "seat", "withdraw"),
                )
            if not ok:
                return stage + ":" + self.failure.details["reason"]
            if stage in ("grasp", "above_pins", "seat"):
                # At a hard stop, even small contact deflections can push encoders
                # out of range and prevent planning the withdrawal or breakaway.
                q = self.current_10dof()[:7]
                margin = np.minimum(q - self.arm_limits[:, 0], self.arm_limits[:, 1] - q)
                if margin.min() < CONTACT_MARGIN_RAD:
                    return stage + ":insufficient_joint_margin"
        return None


def _table_turn(first, disk, mask, degrees):
    """Rotate the part about its center, using its original table footprint."""
    rotation = horizontal_pose([0, 0, 0], degrees)
    rotated = disk @ rotation
    center = disk[:3, 3]
    points = (mask - center) @ rotation[:3, :3].T + center
    place = rotated @ np.linalg.inv(first.tcp_from_disk)
    targets = {
        **first.targets,
        "transfer": _above(place, 0.230),
        "above_pins": _above(place, 0.034),
        "seat": _above(place, 0.003),
        "withdraw": _above(place, 0.034),
        "retreat": _above(place, 0.230),
    }
    return Candidate(first.yaw_deg, "table", degrees, targets, first.tcp_from_disk), rotated, points


def _as_plan(pair):
    return {
        "ok": True,
        "branch": pair.branch,
        "yaw_deg": pair.yaw_deg,
        "turn_deg": pair.turn_deg,
        "targets": {
            key: matrix_to_pose(value, frame="base_link") for key, value in pair.targets.items()
        },
        "tcp_from_disk": matrix_to_pose(pair.tcp_from_disk, frame="tcp"),
    }


def _preview_regrasp(pick, held, pairs, prefixes, disk, rotary, mask, box_z, rejected):
    """Try one table turn only when a reachable pick failed downstream."""
    usable = {}
    for pair in pairs:
        if not prefixes[pair.yaw_deg][0]:
            usable.setdefault(pair.yaw_deg, pair)
    for first in sorted(usable.values(), key=lambda p: abs(p.yaw_deg - 35))[:2]:
        if not 25 < abs(first.turn_deg) <= 95:
            continue
        for amount in (35, 30, 40):
            degrees = math.copysign(amount, first.turn_deg)
            if abs(first.turn_deg - degrees) >= abs(first.turn_deg):
                continue
            table, rotated, points = _table_turn(first, disk, mask, degrees)
            held.public_qpos[:] = prefixes[first.yaw_deg][1]
            failure = held.check(table, ("transfer", "above_pins", "seat"), holding=True)
            if not failure:
                pick.public_qpos[:] = held.public_qpos
                failure = pick.check(table, ("withdraw", "retreat"), holding=False)
            if failure:
                rejected["table:" + failure] += 1
                continue
            released = pick.public_qpos.copy()
            options = candidates(rotated, rotary, points, box_z)
            options = [p for p in options if p.yaw_deg in usable and p.branch == first.branch]
            for second in sorted(options, key=lambda p: abs(p.yaw_deg - 35))[:2]:
                pick.public_qpos[:] = released
                failure = pick.check(second, ("pregrasp", "hover", "grasp"), holding=False)
                if not failure:
                    held.public_qpos[:] = pick.public_qpos
                    failure = held.check(
                        second,
                        ("breakaway", "lift", "raise", "transfer", "above_pins", "seat"),
                        holding=True,
                    )
                if not failure:
                    return {
                        **_as_plan(second),
                        "intermediate": _as_plan(table),
                        "rejected": dict(rejected),
                    }
                rejected["regrasp:" + failure] += 1
    return None


def plan_rotary_grasp(adapter, scene, disk, rotary, mask, box_z):
    """Return the first fully screened pair, caching shared pick prefixes."""
    encoders = adapter.encoder_qpos()
    pick = _Preview(adapter, encoders, scene)
    held = _Preview(adapter, encoders, scene, disk)
    pairs = candidates(disk, rotary, mask, box_z)
    prefixes = {}
    rejected = Counter()
    for pair in pairs:
        if pair.yaw_deg not in prefixes:
            pick.public_qpos[:] = encoders
            failure = pick.check(pair, ("pregrasp", "hover", "grasp"), holding=False)
            if not failure:
                held.public_qpos[:] = pick.public_qpos
                failure = held.check(pair, ("breakaway", "lift", "raise"), holding=True)
            prefixes[pair.yaw_deg] = (failure, held.public_qpos.copy())
        failure, lifted = prefixes[pair.yaw_deg]
        if not failure:
            held.public_qpos[:] = lifted
            failure = held.check(pair, ("transfer", "above_pins", "seat"), holding=True)
        if failure:
            rejected[failure] += 1
            continue
        return {**_as_plan(pair), "rejected": dict(rejected)}
    recovery = _preview_regrasp(pick, held, pairs, prefixes, disk, rotary, mask, box_z, rejected)
    if recovery:
        return recovery
    return {"ok": False, "reason": "no_feasible_grasp", "rejected": dict(rejected)}
