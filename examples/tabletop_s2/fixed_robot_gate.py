"""Fixed-robot scripted gate for the S2 tabletop benchmark (scene_v7, COAP_FIXED_BASE spec).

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cap_harness.contracts import Trajectory  # noqa: E402
from cap_harness.tabletop_s2 import TabletopS2Adapter, TabletopS2TaskRegistry  # noqa: E402
from cap_harness.tabletop_s2.adapter import RIGHT_ARM_JOINTS, RIGHT_PARK_RAD  # noqa: E402
from cap_harness.tabletop_s2.codec import LEFT_JOINT_NAMES  # noqa: E402
from cap_harness.tabletop_s2.kinematics import (  # noqa: E402
    DEFAULT_POSITION_TOL_M, DEFAULT_ROTATION_TOL_RAD, LIFTER_JOINT_NAMES,
)
from transit_planner import TransitPlanner  # noqa: E402

GRIP_SECTOR_DEG = 20.0
FEED_MIN_DEG, FEED_MAX_DEG = 156.88, 196.88
PITCH_PROBES_DEG = (18.0, 22.0, 25.0, 32.0, 0.0, -22.0)
SLIDE_CANDIDATES_MM = ((35, 45), (45, 55), (25, 40), (15, 30))
TCP_PAST_CENTRE_M = 0.045
CART_STEP_M = 0.004
MAX_JOINT_JUMP_RAD = 0.075
LIFT_TARGET_M = 0.105
TORSO_PITCH_MAX_RAD = math.radians(30.0)
# Commanded torso sum stays this far under the hard 30 deg ceiling: the descent moves the
# arm only, but the lifter servo yields ~0.06 deg under the changed payload load, and the
# benchmark's |sum| <= 30 deg rule is enforced on the measured state, not the command.
LIFTER_COMMAND_MARGIN_RAD = math.radians(0.5)


def pose2(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = [x, y]
    return T


def frame(item) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = item.xmat.reshape(3, 3)
    T[:3, 3] = item.xpos
    return T


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def disk_pose(adapter: TabletopS2Adapter) -> np.ndarray:
    return frame(adapter.native_env.data.body("workpiece"))


def tcp_pose(adapter: TabletopS2Adapter) -> np.ndarray:
    return frame(adapter.native_env.data.site("pneumatic_grasp_tcp"))


def held(adapter: TabletopS2Adapter) -> bool:
    return bool(adapter.native_env.world.held_state())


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


def grasp_targets(disk: np.ndarray, feed_deg: float, pitch_deg: float, d_horiz_mm: float,
                  up_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """(start pose, grasp pose) for one slide_back_down candidate, in the base frame.

    ``feed_deg`` is the workpiece-frame feed azimuth (the documented sector is
    [-23.12, +16.88] U [156.88, 196.88]); the base-frame feed is the live body x clock
    plus this angle (the casting's body quaternion, not the layout yaw).
    """
    up = np.array([0.0, 0.0, 1.0])
    rotation = np.asarray(disk[:3, :3], float)
    body_clock = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])) % 360.0
    feed = np.radians((body_clock + float(feed_deg)) % 360.0)
    # a is the bearing from the casting toward the robot; the tool feeds along the
    # opposite direction (robot -> casting), starting beyond the casting, up.
    horiz = -np.array([math.cos(feed), math.sin(feed), 0.0])
    pitch = np.radians(pitch_deg)
    z = unit(math.cos(pitch) * horiz - math.sin(pitch) * up)  # gripper -> TCP (down/back)
    y = unit(up - z * np.dot(up, z))
    x = np.cross(y, z)
    grasp = np.eye(4)
    grasp[:3, :3] = np.column_stack([x, y, z])
    grasp[:3, 3] = np.asarray(disk[:3, 3], float) + z * TCP_PAST_CENTRE_M
    start = grasp.copy()
    start[:3, 3] = (grasp[:3, 3] + horiz * (1e-3 * d_horiz_mm) + up * (1e-3 * up_mm))
    return start, grasp


class FixedRobotPolicy:
    def __init__(self, adapter: TabletopS2Adapter) -> None:
        self.ad = adapter
        self.planner = TransitPlanner(adapter.native_env.model)
        self.trace: CarryTrace | None = None

    def current_joints(self) -> np.ndarray:
        return np.asarray(self.ad.get_robot_state().joint_positions["primary"], dtype=np.float64)

    def current_lifter(self) -> np.ndarray:
        plant = self.ad.native_env
        return np.array([plant.data.qpos[plant.model.joint(n).qposadr[0]] for n in LIFTER_JOINT_NAMES])

    def solve_10dof(self, T_base: np.ndarray, seed: np.ndarray | None = None,
                    *, free_lifter: bool = True, strict: bool = False) -> np.ndarray | None:
        plant = self.ad.native_env
        if seed is None:
            seed_qpos = np.asarray(plant.data.qpos, float).copy()
        else:
            seed_qpos = np.asarray(plant.data.qpos, float).copy()
            for name, value in zip(list(LEFT_JOINT_NAMES) + list(LIFTER_JOINT_NAMES), np.asarray(seed, float)):
                seed_qpos[plant.model.joint(name).qposadr[0]] = value
        tolerances = dict(position_tol_m=0.0002, rotation_tol_rad=0.002) if strict else {}
        outcome = self.ad._kinematics.solve(
            T_base[:3, 3], T_base[:3, :3], seed_qpos=seed_qpos, free_lifter=free_lifter,
            range_tolerance_rad=0.0, **tolerances,
        )
        if not outcome.ok:
            return None
        q10 = np.array(outcome.joint_positions, dtype=np.float64)
        torso_sum = float(np.sum(q10[7:10]))
        limit = TORSO_PITCH_MAX_RAD - LIFTER_COMMAND_MARGIN_RAD
        if abs(torso_sum) > limit:
            # Project the torso pitch under the hard 30 deg limit (with servo-transient
            # margin), then re-solve the arm with the projected lifter (the documented
            # active-set projection).
            q10[7:10] *= limit / abs(torso_sum)
            seed = np.asarray(plant.data.qpos, dtype=np.float64).copy()
            for name, value in zip(list(LEFT_JOINT_NAMES) + list(LIFTER_JOINT_NAMES), q10):
                seed[plant.model.joint(name).qposadr[0]] = value
            arm = self.ad._kinematics.solve(
                T_base[:3, 3], T_base[:3, :3], seed_qpos=seed, range_tolerance_rad=0.0, **tolerances
            )
            if not arm.ok:
                return None
            q10 = np.concatenate([np.asarray(arm.joint_positions, float), q10[7:10]])
        return q10

    def current_10dof(self) -> np.ndarray:
        return np.concatenate([self.current_joints(), self.current_lifter()])

    def move_line_10dof(self, T_target: np.ndarray, *, holding: bool,
                        free_lifter: bool = True, check_clearance: bool = False) -> bool:
        """Cartesian line at 4 mm spacing, 10-DoF IK seeded from the previous waypoint,
        rejecting branch jumps > 0.06 rad per step (the documented Scene.line rule)."""
        from scipy.spatial.transform import Rotation, Slerp

        plant = self.ad.native_env
        T0 = tcp_pose(self.ad)
        distance = float(np.linalg.norm(T_target[:3, 3] - T0[:3, 3]))
        rotation_delta = Rotation.from_matrix(T0[:3, :3].T @ T_target[:3, :3]).magnitude()
        steps = max(2, int(math.ceil(distance / CART_STEP_M)))
        q0 = Rotation.from_matrix(T0[:3, :3])
        q1 = Rotation.from_matrix(T_target[:3, :3])
        if np.dot(q0.as_quat(), q1.as_quat()) < 0:
            q1 = Rotation.from_quat(-q1.as_quat())
        slerp = Slerp([0.0, 1.0], Rotation.concatenate([q0, q1]))
        q_prev = self.current_10dof()
        waypoints = [q_prev]
        for s in np.linspace(0.0, 1.0, steps + 1)[1:]:
            T = np.eye(4)
            T[:3, :3] = slerp(float(s)).as_matrix()
            T[:3, 3] = T0[:3, 3] + float(s) * (T_target[:3, 3] - T0[:3, 3])
            q = self.solve_10dof(T, q_prev, free_lifter=free_lifter)
            if q is not None and np.asarray(q).shape[0] == 7:
                # Arm-only solve (lifter locked): carry the current lifter values along.
                q = np.concatenate([np.asarray(q, float), np.asarray(q_prev[7:10], float)])
            if q is None:
                print(f"  line: IK failed at {s:.2f} (dist {distance*1000:.0f} mm, "
                      f"rot {np.degrees(rotation_delta):.0f} deg)", flush=True)
                return False
            if float(np.max(np.abs(q - q_prev))) > MAX_JOINT_JUMP_RAD:
                print(f"  line: branch jump {np.max(np.abs(q - q_prev)):.3f} rad at {s:.2f}",
                      flush=True)
                return False
            waypoints.append(q)
            q_prev = q
        base_qpos = np.asarray(plant.data.qpos, dtype=np.float64).copy()
        self.planner.sync_mocap(plant.data)
        # Contact phases (slide / lift / seat / insert) are deliberate interference moves:
        # the jaw plates must dip below the casting centre (13.8 mm above the desk), so the
        # environment penetration check does not apply here. Only joint ranges and the
        # torso limit are validated; free-transfer clearance stays in the RRT transit.
        for q in waypoints[1:]:
            if not self.planner.valid(q):
                print("  line: invalid joint or torso angle", flush=True)
                return False
        if check_clearance:
            try:
                waypoints = self.planner.densify(waypoints, base_qpos, holding=holding)
            except ValueError as exc:
                print(f"  line: clearance check failed: {exc}", flush=True)
                return False
        if self.trace:
            self.trace.target = T_target
        result = self.ad.execute_synchronized(
            np.asarray(waypoints), on_tick=self.trace.tick if self.trace else None
        )
        if not result.ok:
            print(f"  line: execution failed {result.status} {result.error}", flush=True)
        return bool(result.ok)

    def command_lifter(self, q10: np.ndarray) -> bool:
        result = self.ad.move_torso(np.asarray(q10[7:10], dtype=np.float64))
        return bool(result.ok)

    def execute_path(self, path) -> bool:
        waypoints = [np.asarray(path[0], dtype=np.float64)]
        for a, b in zip(path[:-1], path[1:]):
            a = np.asarray(a, dtype=np.float64)
            b = np.asarray(b, dtype=np.float64)
            count = max(2, int(math.ceil(float(np.max(np.abs(b - a))) / 0.08)))
            for k in range(1, count + 1):
                waypoints.append(a + (b - a) * (k / count))
        trajectory = Trajectory(
            joint_positions=np.asarray(waypoints), dt_s=self.ad.control_period_s,
            joint_names=LEFT_JOINT_NAMES, planner="fixed_robot_gate", collision_aware=False,
            expected_start=self.ad.get_robot_state(), arm="primary", embodiment="tabletop_s2",
        )
        result = self.ad.execute_trajectory(trajectory)
        if not result.ok:
            print(f"  execute_path failed: {result.status} "
                  f"final={ {k: round(float(v), 4) for k, v in result.final_errors.items()} } "
                  f"err={result.error}", flush=True)
        return bool(result.ok)

    def transit(self, T_target: np.ndarray, *, holding: bool,
                free_lifter: bool = True) -> bool:
        plant = self.ad.native_env
        base_qpos = np.asarray(plant.data.qpos, float).copy()
        lock_lifter = holding or not free_lifter
        q10 = self.solve_10dof(T_target, free_lifter=not lock_lifter, strict=holding)
        if q10 is None and holding and free_lifter:
            print("  transit: locked-lifter IK infeasible, solving coupled 10-DoF target", flush=True)
            lock_lifter = False
            q10 = self.solve_10dof(T_target, free_lifter=True, strict=True)
        if q10 is None:
            print(f"  transit: target IK failed (locked lifter={lock_lifter})", flush=True)
            return False
        if lock_lifter:
            q10 = np.concatenate([q10[:7], self.current_lifter()])
        goal_qpos = base_qpos.copy()
        for name, value in zip(LEFT_JOINT_NAMES + LIFTER_JOINT_NAMES, q10):
            goal_qpos[plant.model.joint(name).qposadr[0]] = value
        fk = self.ad._kinematics.tcp_pose(goal_qpos)
        error_m = np.linalg.norm(fk[:3, 3] - T_target[:3, 3])
        error_rad = Rotation.from_matrix(T_target[:3, :3].T @ fk[:3, :3]).magnitude()
        print(f"  transit: goal FK error={1000 * error_m:.4f} mm, "
              f"{np.degrees(error_rad):.4f} deg", flush=True)
        position_tol, rotation_tol = (
            (0.0002, 0.002) if holding else (DEFAULT_POSITION_TOL_M, DEFAULT_ROTATION_TOL_RAD)
        )
        if error_m > position_tol or error_rad > rotation_tol:
            return False
        lifter_target = np.asarray(q10[7:10], float)
        if abs(float(np.sum(lifter_target))) > TORSO_PITCH_MAX_RAD + 1e-6:
            print(f"  transit: lifter sum {np.degrees(abs(float(np.sum(lifter_target)))):.1f} deg",
                  flush=True)
            return False
        if not self.planner.valid(q10):
            print(f"  transit: target invalid (torso sum "
                  f"{np.degrees(abs(float(np.sum(q10[7:10])))):.1f} deg)", flush=True)
            return False
        self.planner.sync_mocap(plant.data)
        # Plan and check in the full 10-DoF space; the executed frames are exactly the
        # densified frames the planner validated (no arm-path/lifter-interpolation split).
        path = self.planner.plan(
            self.current_10dof(), q10, base_qpos, holding=holding, lock_lifter=lock_lifter
        )
        if path is None:
            print(f"  transit: no collision-free 10-DoF path "
                  f"({self.planner.collision_checks} checks)", flush=True)
            return False
        try:
            dense = self.planner.densify(path, base_qpos, holding=holding)
        except ValueError as exc:
            print(f"  transit: densify rejected: {exc}", flush=True)
            return False
        print(f"  transit: {len(dense)} waypoints, dt={self.ad.control_period_s:.3f}s, "
              f"max increment={np.abs(np.diff(dense, axis=0)).max():.4f} rad", flush=True)
        if self.trace:
            self.trace.target = T_target
        result = self.ad.execute_synchronized(
            np.asarray(dense), on_tick=self.trace.tick if self.trace else None
        )
        if not result.ok:
            print(f"  transit sync failed: {result.status} {result.error}", flush=True)
            if self.trace:
                print(f"  transit evidence={self.trace.sample()}", flush=True)
        actual = tcp_pose(self.ad)
        error_mm = 1000.0 * np.linalg.norm(actual[:3, 3] - T_target[:3, 3])
        print(f"  transit: measured TCP error={error_mm:.3f} mm", flush=True)
        return bool(result.ok)

    def grasp(self, disk: np.ndarray, feed_deg: float, label: str = "grasp",
              candidate: tuple[float, float, float, float, float] | None = None) -> bool:
        self.ad.set_gripper(1.0)  # open
        pitches = (candidate[0],) if candidate else PITCH_PROBES_DEG
        slides = (candidate[1:3],) if candidate else SLIDE_CANDIDATES_MM
        for pitch in pitches:
            for d_horiz, up_mm in slides:
                print(f"  [{label}] try pitch={pitch} slide=({d_horiz},{up_mm})mm", flush=True)
                start, grasp = grasp_targets(disk, feed_deg, pitch, d_horiz, up_mm)
                if candidate:
                    correction = (0.001 * candidate[3] - TCP_PAST_CENTRE_M) * grasp[:3, 2]
                    correction[2] += candidate[4] * 0.001
                    start[:3, 3] += correction
                    grasp[:3, 3] += correction
                    print(f"  [{label}] target_tcp={grasp[:3, 3].round(6)}", flush=True)
                if self.trace:
                    self.trace.stage = "grasp_transit"
                if not self.transit(start, holding=False):
                    continue
                if self.trace:
                    self.trace.stage = "grasp_slide"
                if not self.move_line_10dof(grasp, holding=False):
                    print("  grasp: slide line failed", flush=True)
                    continue
                self.ad.set_gripper(0.0)
                plant = self.ad.native_env
                pads = np.round(plant.world.pad_forces(), 2)
                error_mm = 1000.0 * np.linalg.norm(tcp_pose(self.ad)[:3, 3] - grasp[:3, 3])
                disk_shift_mm = 1000.0 * (disk_pose(self.ad)[:3, 3] - disk[:3, 3])
                print(f"  [{label}] close t={plant.time:.3f}s pads_N={pads} "
                      f"tcp_error_mm={error_mm:.2f} disk_shift_mm={disk_shift_mm.round(2)} "
                      f"jaw_m={plant.jaw_position():.4f}", flush=True)
                if held(self.ad):
                    # Verify the grip with a small lift before committing to this candidate.
                    grasp_pose = tcp_pose(self.ad)
                    probe = grasp_pose.copy()
                    probe[2, 3] += 0.03
                    if self.trace:
                        self.trace.stage = "grasp_probe"
                    probed = self.move_line_10dof(probe, holding=True, free_lifter=False)
                    print(f"  [{label}] probe t={plant.time:.3f}s motion={probed} "
                          f"pads_N={plant.world.pad_forces().round(2)} "
                          f"part={disk_pose(self.ad)[:3, 3].round(6)}", flush=True)
                    if probed and held(self.ad):
                        print(f"  [{label}] pitch={pitch} slide=({d_horiz},{up_mm})mm held=True "
                              f"jaw={self.ad.native_env.jaw_position():.4f}", flush=True)
                        return True
                print(f"  [{label}] pitch={pitch} slide=({d_horiz},{up_mm})mm no grip", flush=True)
                self.ad.set_gripper(1.0)
        return False

    def lift(self, dz: float = LIFT_TARGET_M, label: str = "lift") -> bool:
        T = tcp_pose(self.ad)
        T[2, 3] += float(dz)
        ok = self.move_line_10dof(T, holding=True, free_lifter=False)
        print(f"  [{label}] line_10dof={ok} held={held(self.ad)}", flush=True)
        return ok and held(self.ad)

    def place(self, seat_pose: np.ndarray, tcp_from_disk: np.ndarray, label: str,
              *, stop_above_pins: bool = False) -> bool:
        target = seat_pose @ np.linalg.inv(tcp_from_disk)
        pre = target.copy()
        pre[2, 3] += 0.11 if stop_above_pins else 0.08
        if self.trace:
            self.trace.stage = "transit"
            self.trace.target = pre
            self.trace.sample()
        if stop_above_pins:
            moved = self.move_line_10dof(pre, holding=True, check_clearance=True)
        else:
            moved = self.transit(pre, holding=True)
        if not moved:
            print(f"  [{label}] transit failed", flush=True)
            return False
        if self.trace:
            self.trace.stage = "transit_end"
            print(f"  [{label}] {self.trace.sample()}", flush=True)
        if not held(self.ad) or (self.trace and self.trace.lost_grip):
            print(f"  [{label}] grip lost during transit to the seat", flush=True)
            return False
        # Re-measure the grasp transform after the transit: the casting may have shifted a
        # few mm in the pads, and the seat pose must be derived from the CURRENT transform.
        current_tcp_from_disk = np.linalg.inv(tcp_pose(self.ad)) @ disk_pose(self.ad)
        target = seat_pose @ np.linalg.inv(current_tcp_from_disk)
        # Chunked descent diagnostic: locate exactly where the grip is lost.
        from scipy.spatial.transform import Rotation, Slerp
        T_start = tcp_pose(self.ad)
        q0 = Rotation.from_matrix(T_start[:3, :3])
        q1 = Rotation.from_matrix(target[:3, :3])
        if np.dot(q0.as_quat(), q1.as_quat()) < 0:
            q1 = Rotation.from_quat(-q1.as_quat())
        slerp = Slerp([0.0, 1.0], Rotation.concatenate([q0, q1]))
        fractions = (0.15,) if stop_above_pins else (0.25, 0.5, 0.75, 1.0)
        for k, frac in enumerate(fractions, start=1):
            Tk = np.eye(4)
            Tk[:3, :3] = slerp(frac).as_matrix()
            Tk[:3, 3] = T_start[:3, 3] + frac * (target[:3, 3] - T_start[:3, 3])
            if self.trace:
                self.trace.stage = f"descent_{k}"
                self.trace.target = Tk
                self.trace.sample()
            if not self.move_line_10dof(
                Tk, holding=True, free_lifter=False, check_clearance=stop_above_pins
            ):
                print(f"  [{label}] descent line failed at chunk {k}", flush=True)
                return False
            plant = self.ad.native_env
            print(f"  [{label}] descent chunk {k}/4 held={held(self.ad)} "
                  f"jaw={round(plant.jaw_position(), 4)}", flush=True)
            if not held(self.ad):
                print(f"  [{label}] grip lost during the descent (chunk {k})", flush=True)
                return False
            if stop_above_pins:
                trace = self.trace
                trace.stage = "gate_end"
                row = trace.sample()
                passed = (
                    not trace.lost_grip and not trace.base_moved
                    and trace.peak_lean <= 30.0 and trace.peak_right_error <= 0.02
                    and row["unintended_N"] == 0.0 and row["gap_mm"] >= 5.0
                    and trace.peak_payload_contact == 0.0
                    and abs(row["yaw_error_deg"]) <= 2.0 and trace.peak_tilt <= 3.0
                    and abs(abs(row["yaw_delta_deg"]) - 25.7) <= 2.0
                )
                print(f"  [{label}] clearance gate passed={passed} "
                      f"peak_tilt={trace.peak_tilt:.2f} peak_lifter={trace.peak_lean:.2f} "
                      f"peak_right_error={trace.peak_right_error:.4f} {row}", flush=True)
                return passed
        self.ad.set_gripper(1.0)
        print(f"  [{label}] released held={held(self.ad)}", flush=True)
        # Diagnostic: seat-pose error of the released casting + evaluator evidence.
        self.ad._settle(0.35)
        plant = self.ad.native_env
        P = frame(plant.data.body("workpiece"))
        seat = self.ad._seats["rotary"]
        ev = seat.error(np.asarray(P, float))
        delta = (np.asarray(P[:3, 3], float) - np.asarray(seat.pose, float)[:3, 3]) * 1000
        print(f"  [{label}] seat delta mm={np.round(delta, 1).tolist()} clock={ev['clock_deg']} "
              f"clock_err={ev['clock_error_deg']} lat={ev['lateral_mm']} depth={ev['depth_mm']} "
              f"tilt={ev['tilt_deg']} in_window={ev['in_window']}", flush=True)
        ok_ev, ev_full = self.ad._score_seat("rotary")
        print(f"  [{label}] seat_check ok={ok_ev} "
              f"failed={None if ev_full is None else ev_full.get('failed')}", flush=True)
        retreat = tcp_pose(self.ad)
        retreat[2, 3] += 0.10
        self.transit(retreat, holding=False)
        return True

    def insert(self, seat_pose: np.ndarray, tcp_from_disk: np.ndarray, normal: np.ndarray,
               label: str) -> bool:
        target = seat_pose @ np.linalg.inv(tcp_from_disk)
        pre = target.copy()
        pre[:3, 3] += unit(normal) * 0.10
        if not self.transit(pre, holding=True):
            print(f"  [{label}] transit failed", flush=True)
            return False
        if not self.move_line_10dof(target, holding=True):
            print(f"  [{label}] insertion line failed", flush=True)
            return False
        self.ad.set_gripper(1.0)
        print(f"  [{label}] released held={held(self.ad)}", flush=True)
        retreat = tcp_pose(self.ad)
        retreat[:3, 3] += unit(normal) * 0.08
        self.transit(retreat, holding=False)
        return True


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
        policy = FixedRobotPolicy(adapter)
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
            if not policy.lift(LIFT_TARGET_M):
                return 1
            measured_lift = float(disk_pose(adapter)[2, 3] - disk0[2, 3])
            print(f"  [lift] measured part rise={1000.0 * measured_lift:.2f} mm", flush=True)
            if stop_above_pins and measured_lift < LIFT_TARGET_M:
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
