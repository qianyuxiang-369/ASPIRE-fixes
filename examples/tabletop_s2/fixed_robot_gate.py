"""Fixed-robot scripted gate for the S2 tabletop benchmark (scene_v7, COAP_FIXED_BASE spec).

Orchestration only: the verified 10-DoF drivers live in ``cap_harness.tabletop_s2.drivers``
and the collision-aware RRT in ``cap_harness.tabletop_s2.transit_planner``. The gate adds
per-tick evidence collection (``CarryTrace``) and the stop-above-pins clearance verdict.

Implements the documented grasp convention (FIXED_ROBOT_BENCHMARK_AND_REGIONS.md):
  * `slide_back_down`: start above/beyond the casting along the feed azimuth, slide back
    and down into the rim; V pads engage the wide faces at clocks 86.88/266.88 deg
    (feed azimuth window 156.88-196.88 deg, +/-20 deg sector).
  * fixed base: chassis is never commanded; the right arm is parked at RIGHT_PARK.
  * 10-DoF planning: the lifter joints are solved jointly with the left arm and then
    commanded through `move_torso`.

Calibration target: `fixed_robot_v7_success4` (the 4 verified FULL-PASS layouts); the
documented baseline (tabletop-integ @ 99c86bf) scores 4/12 on `fixed_robot_v7_12`.

Run (from the ASPIRE repo root, tabletop venv):
    MUJOCO_GL=egl third_party/Fenglong_EdenSim/.venv-tabletop/bin/python \
        examples/tabletop_s2/fixed_robot_gate.py --suite fixed_robot_v7_success4 --case 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cap_harness.tabletop_s2 import TabletopS2Adapter, TabletopS2TaskRegistry  # noqa: E402
from cap_harness.tabletop_s2.adapter import RIGHT_ARM_JOINTS, RIGHT_PARK_RAD  # noqa: E402
from cap_harness.tabletop_s2.codec import LEFT_JOINT_NAMES  # noqa: E402
from cap_harness.tabletop_s2.drivers import (  # noqa: E402
    FixedRobotDrivers, disk_pose, frame, held, tcp_pose,
)
from cap_harness.tabletop_s2.kinematics import LIFTER_JOINT_NAMES  # noqa: E402


class CarryTrace:
    """Gate-only readout of payload, contact, and measured posture for one transfer."""

    def __init__(self, adapter: TabletopS2Adapter, path: Path, seat: np.ndarray) -> None:
        from mujoco import mj_contactForce

        self.ad = adapter
        self.plant = adapter.native_env
        model, data = self.plant.model, self.plant.data
        self.part = model.body("workpiece").id
        self.robot = model.body_rootid[model.body("base_link").id]
        self.part_start = disk_pose(adapter)
        self.relative_start = np.linalg.inv(tcp_pose(adapter)) @ self.part_start
        self.seat = seat
        self.contact_force = mj_contactForce
        self.stage = "start"
        self.target = None
        self.reference = None
        self.carrying = False
        self.lost_grip = False
        self.peak_tilt = 0.0
        self.peak_lean = 0.0
        self.peak_right_error = 0.0
        self.peak_payload_contact = 0.0
        self.right_q = [model.joint(n).qposadr[0] for n in RIGHT_ARM_JOINTS]
        self.arm_q = [model.joint(n).qposadr[0] for n in LEFT_JOINT_NAMES]
        self.lifter_q = [model.joint(n).qposadr[0] for n in LIFTER_JOINT_NAMES]
        self.actuators = [model.actuator(f"s2_{n}").id for n in LEFT_JOINT_NAMES + LIFTER_JOINT_NAMES]
        self.base_start = np.asarray(self.plant.base_true).copy()
        self.reset_part = np.asarray(self.plant.audit.poses[0]).copy()
        self.base_moved = False
        self.pin_top = max(
            self.mesh_vertices(model.geom(n).id)[:, 2].max()
            for n in ("rotary_pilot", "rotary_pointed_pin")
        )
        part_geoms = np.flatnonzero(model.geom_bodyid == self.part)
        vertices = np.concatenate([
            self.mesh_vertices(i) for i in part_geoms if model.geom_dataid[i] >= 0
        ])
        self.local_part_vertices = (
            (vertices - self.part_start[:3, 3]) @ self.part_start[:3, :3]
        )
        self.file = path.open("w", encoding="utf-8")

    def start_carry(self) -> None:
        self.carrying = True
        self.part_start = disk_pose(self.ad)
        self.relative_start = np.linalg.inv(tcp_pose(self.ad)) @ self.part_start

    def mesh_vertices(self, geom: int) -> np.ndarray:
        model, data = self.plant.model, self.plant.data
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
        return vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]

    def sample(self) -> dict:
        model, data = self.plant.model, self.plant.data
        part = disk_pose(self.ad)
        tcp = tcp_pose(self.ad)
        relative = np.linalg.inv(tcp) @ part

        def yaw(matrix):
            return math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))

        def wrap(angle):
            return (angle + 180.0) % 360.0 - 180.0

        pairs = {}
        for i, contact in enumerate(data.contact[:data.ncon]):
            a, b = map(int, contact.geom)
            body_a, body_b = model.geom_bodyid[[a, b]]
            moving_a = body_a == self.part or model.body_rootid[body_a] == self.robot
            moving_b = body_b == self.part or model.body_rootid[body_b] == self.robot
            tool_part = (body_a == self.part) != (body_b == self.part) and moving_a and moving_b
            if moving_a != moving_b or (tool_part and not self.carrying):
                force = np.zeros(6)
                self.contact_force(model, data, i, force)
                if force[0] > 0:
                    key = " / ".join(sorted((model.geom(a).name or "", model.geom(b).name or "")))
                    pairs[key] = max(pairs.get(key, 0.0), float(force[0]))
                    if self.carrying and self.part in (body_a, body_b):
                        self.peak_payload_contact = max(self.peak_payload_contact, float(force[0]))
        grip = held(self.ad)
        tilt = math.degrees(math.acos(float(np.clip(part[2, 2], -1.0, 1.0))))
        lean = math.degrees(abs(float(np.sum(data.qpos[self.lifter_q]))))
        right_error = float(np.max(np.abs(data.qpos[self.right_q] - RIGHT_PARK_RAD)))
        if self.carrying:
            self.lost_grip |= not grip
            self.peak_tilt = max(self.peak_tilt, tilt)
        self.peak_lean = max(self.peak_lean, lean)
        self.peak_right_error = max(self.peak_right_error, right_error)
        self.base_moved |= not np.array_equal(self.plant.base_true, self.base_start)
        row = dict(
            t=round(float(data.time), 6), stage=self.stage, held=grip,
            pad_N=self.plant.world.pad_forces().tolist(), jaw_m=float(self.plant.jaw_position()),
            tilt_deg=tilt, lifter_deg=lean, right_error_rad=right_error,
            base_move_mm=1000.0 * float(np.linalg.norm(self.plant.base_true[:2] - self.base_start[:2])),
            yaw_delta_deg=wrap(yaw(part) - yaw(self.part_start)),
            yaw_from_reset_deg=wrap(yaw(part) - yaw(self.reset_part)),
            yaw_error_deg=wrap(yaw(part) - yaw(self.seat)),
            gap_mm=1000.0 * float(
                (self.local_part_vertices @ part[2, :3] + part[2, 3]).min() - self.pin_top
            ),
            grasp_shift_mm=1000.0 * float(np.linalg.norm(relative[:3, 3] - self.relative_start[:3, 3])),
            grasp_rotation_deg=float(Rotation.from_matrix(
                self.relative_start[:3, :3].T @ relative[:3, :3]
            ).magnitude() * 180.0 / np.pi),
            contacts_N=pairs,
            peak_payload_contact_N=self.peak_payload_contact,
            unintended_N=self.ad._station_contact_peak(),
        )
        if self.target is not None:
            row["tcp_error_mm"] = 1000.0 * float(np.linalg.norm(tcp[:3, 3] - self.target[:3, 3]))
            row["tcp_error_deg"] = float(np.degrees(Rotation.from_matrix(
                self.target[:3, :3].T @ tcp[:3, :3]
            ).magnitude()))
        if self.reference is not None:
            row["target_q_rad"] = self.reference.tolist()
            row["actual_q_rad"] = data.qpos[self.arm_q + self.lifter_q].tolist()
            row["actuator_force_Nm"] = data.actuator_force[self.actuators].tolist()
        self.file.write(json.dumps(row) + "\n")
        return row

    def tick(self, reference: np.ndarray) -> None:
        self.reference = reference
        self.sample()


def run(suite: str, case: int, replicate: int, sensors: str,
        trace_path: Path | None = None, *, stop_above_pins: bool = False,
        grasp_profile: list[float] | None = None) -> int:
    registry = TabletopS2TaskRegistry()
    metadata = registry.resolve(suite, case)
    adapter = TabletopS2Adapter(
        registry=registry, sensors=sensors, replicate=replicate, settle_tolerance_rad=0.07
    )
    try:
        observation = adapter.reset(metadata, replicate)
        print(f"reset {suite}:{case} replicate={replicate} sensors={sensors} "
              f"fixed_base={metadata.fixed_base} cam={tuple(observation.cameras['s2_head_rgbd'].rgb.shape)}",
              flush=True)
        seats = adapter._seats
        # Nearest valid seat clock (B1 183.12 / B2 151.12): the casting's clock in the
        # seat face frame decides which hole pair needs the smaller tool rotation.
        seat = seats["rotary"]
        disk0 = disk_pose(adapter)
        rel = np.linalg.inv(np.asarray(seat.face, float)) @ np.asarray(disk0, float)
        clock0 = math.degrees(math.atan2(rel[1, 0], rel[0, 0]))
        valid = getattr(seat, "valid", [seat.clock])
        chosen_clock = min(valid, key=lambda c: abs((clock0 - c + 180.0) % 360.0 - 180.0))
        c, s_ = math.cos(math.radians(chosen_clock)), math.sin(math.radians(chosen_clock))
        T_clock = np.array([[c, -s_, 0.0, 0.0], [s_, c, 0.0, 0.0],
                            [0.0, 0.0, 1.0, seat.gap + seat.half_h], [0.0, 0.0, 0.0, 1.0]])
        rotary = np.asarray(seat.face, float) @ T_clock
        print(f"seat clock: casting {clock0:.2f} -> chosen {chosen_clock:.2f} "
              f"(valid {sorted(valid)})", flush=True)
        spindle = np.asarray(seats["spindle"].pose, float)
        spindle_normal = np.asarray(seats["spindle"].face[:3, 2], float)
        metrics = metadata.case.get("verified_run_metrics") or {}
        feed = float(metrics.get("pick_a_deg", 176.88))
        policy = FixedRobotDrivers(adapter)
        disk = disk_pose(adapter)
        print(f"disk={np.round(disk[:3, 3], 3)} rotary={np.round(rotary[:3, 3], 3)} "
              f"spindle={np.round(spindle[:3, 3], 3)} feed={feed:.2f} deg", flush=True)
        # Feed azimuth search in the WORKPIECE frame (documented sectors).
        feeds = [-3.12, 176.88, 166.88, 186.88, -10.7]
        if feed not in feeds:
            feeds.append(feed)
        if grasp_profile:
            feeds = [grasp_profile[0]]
        if trace_path:
            policy.trace = CarryTrace(adapter, trace_path, rotary)
        try:
            if policy.trace:
                policy.trace.stage = "grasp"
                policy.trace.sample()
            for candidate_feed in feeds:
                print(f"grasp search feed={candidate_feed:.2f} deg", flush=True)
                candidate = tuple(grasp_profile[1:]) if grasp_profile else None
                if policy.grasp(disk, candidate_feed, candidate=candidate):
                    feed = candidate_feed
                    break
            else:
                print("grasp failed", flush=True)
                return 1
            if policy.trace:
                policy.trace.start_carry()
                policy.trace.stage = "lift"
            if not policy.lift(0.105):
                return 1
            measured_lift = float(disk_pose(adapter)[2, 3] - disk0[2, 3])
            print(f"  [lift] measured part rise={1000.0 * measured_lift:.2f} mm", flush=True)
            if stop_above_pins and measured_lift < 0.105:
                return 1
            if policy.trace:
                policy.trace.stage = "lift_end"
                print(f"  [lift] {policy.trace.sample()}", flush=True)
            tcp_from_disk = np.linalg.inv(tcp_pose(adapter)) @ disk_pose(adapter)
            placed = policy.place(rotary, tcp_from_disk, "rotary_place", stop_above_pins=stop_above_pins)
        finally:
            if policy.trace:
                policy.trace.file.close()
                policy.trace = None
        if stop_above_pins or not placed:
            return 0 if placed else 1
        adapter._settle(0.4)
        print(f"rotary latched={adapter._rotary_ok}", flush=True)
        disk_now = disk_pose(adapter)
        if not policy.grasp(disk_now, feed, "regrasp"):
            return 1
        if not policy.lift(0.10):
            return 1
        tcp_from_disk = np.linalg.inv(tcp_pose(adapter)) @ disk_pose(adapter)
        if not policy.insert(spindle, tcp_from_disk, spindle_normal, "spindle_insert"):
            return 1
        ok = adapter.check_success()
        print("check_success:", ok, flush=True)
        print("diagnostics:", {k: adapter.success_diagnostics.get(k) for k in
                               ("rotary", "spindle", "pick_lift_m", "regrasp_lift_m",
                                "max_unintended_station_contact_N", "base_move_mm")}, flush=True)
        return 0 if ok else 1
    finally:
        adapter.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", default="fixed_robot_v7_success4")
    ap.add_argument("--case", type=int, default=0)
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--sensors", choices=("ideal", "realistic"), default="ideal")
    ap.add_argument("--trace", type=Path, help="write diagnostic 2 ms carry samples as JSON lines")
    ap.add_argument("--stop-above-pins", action="store_true", help="verify first descent segment and stop")
    ap.add_argument("--grasp-profile", type=float, nargs=6,
                    metavar=("FEED_DEG", "PITCH_DEG", "PRE_HORIZONTAL_MM", "PRE_UP_MM",
                             "TCP_DEPTH_MM", "TCP_RAISE_MM"),
                    help="exercise one reproducible grasp candidate")
    args = ap.parse_args()
    if args.stop_above_pins and args.trace is None:
        ap.error("--stop-above-pins requires --trace")
    return run(args.suite, args.case, args.replicate, args.sensors, args.trace,
               stop_above_pins=args.stop_above_pins, grasp_profile=args.grasp_profile)


if __name__ == "__main__":
    raise SystemExit(main())
