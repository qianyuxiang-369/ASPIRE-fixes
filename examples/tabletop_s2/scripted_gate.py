"""Scripted end-to-end gate for the S2 tabletop adapter.

A hand-written (non-LLM) policy that exercises the whole ASPIRE path -- reset, RGB-D
observations, IK through the adapter kinematics, Cartesian joint trajectories, the
pneumatic gripper with its replicate ramp, chassis stances (outside the desk), lifter
postures, and the benchmark's two-stage success predicate -- on one layout.

Grasp model (verified on the model + physics):
  * SH3075 piston: 0.000 m = pads open (~107 mm), 0.012 m = closed (~95 mm = casting OD).
  * TCP site: local z = tool axis (+0.35 m from the gripper base), local x = jaw closing,
    local y = casting normal. The TCP is the casting centre; the pad plane sits 21 mm
    behind the TCP along -z, so the TCP is commanded 21 mm past the centre.
  * Working family: casting normal = up, tool axis pitched ~30 deg down and 30 deg
    azimuth off the base->casting direction; the housing then clears the desk.
  * Placement: the casting body pose at the seat is ``Seat.pose``; the TCP target is
    ``T_seat @ inv(T_tcp_disk)`` with the grasp transform frozen while held.

Run (from the ASPIRE repo root, tabletop venv):
    MUJOCO_GL=egl third_party/Fenglong_EdenSim/.venv-tabletop/bin/python \
        examples/tabletop_s2/scripted_gate.py --case 0 --replicate 0
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cap_harness.contracts import Trajectory  # noqa: E402
from cap_harness.tabletop_s2 import TabletopS2Adapter, TabletopS2TaskRegistry  # noqa: E402
from cap_harness.tabletop_s2.codec import LEFT_JOINT_NAMES  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transit_planner import TransitPlanner  # noqa: E402

GRASP_PITCH_DEG = 30.0
GRASP_AZIMUTH_DEG = -30.0
TCP_PAST_CENTRE_M = 0.021
LIFTER_WORK = 0.12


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


def axes(y_axis, z_axis) -> np.ndarray:
    y = unit(y_axis)
    z = unit(np.asarray(z_axis, float) - y * np.dot(y, z_axis))
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def scene_to_base(adapter: TabletopS2Adapter, T_scene: np.ndarray) -> np.ndarray:
    return np.linalg.inv(pose2(*adapter.get_base_pose())) @ T_scene


def base_to_scene(adapter: TabletopS2Adapter, T_base: np.ndarray) -> np.ndarray:
    return pose2(*adapter.get_base_pose()) @ T_base


def disk_pose(adapter: TabletopS2Adapter) -> np.ndarray:
    return frame(adapter.native_env.data.body("workpiece"))


def tcp_pose(adapter: TabletopS2Adapter) -> np.ndarray:
    return frame(adapter.native_env.data.site("pneumatic_grasp_tcp"))


def held(adapter: TabletopS2Adapter) -> bool:
    return bool(adapter.native_env._casting_held())


def grasp_orientation(base_xy, target_xy, up) -> tuple[np.ndarray, np.ndarray]:
    u = unit(np.array([target_xy[0] - base_xy[0], target_xy[1] - base_xy[1], 0.0]))
    theta = np.radians(GRASP_AZIMUTH_DEG)
    uh = u * np.cos(theta) + np.cross(up, u) * np.sin(theta)
    pitch = np.radians(GRASP_PITCH_DEG)
    z = unit(uh * np.cos(pitch) - up * np.sin(pitch))
    return axes(up, z), z


class ScriptedPolicy:
    def __init__(self, adapter: TabletopS2Adapter) -> None:
        self.ad = adapter
        self.planner = TransitPlanner(adapter.native_env.model)

    # ------------------------------------------------------------------ primitives
    def current_joints(self) -> np.ndarray:
        return np.asarray(self.ad.get_robot_state().joint_positions["primary"], dtype=np.float64)

    def execute_path(self, path) -> bool:
        """Execute joint-space waypoints, resampled at <=0.08 rad per control step."""
        waypoints = [np.asarray(path[0], dtype=np.float64)]
        for a, b in zip(path[:-1], path[1:]):
            a = np.asarray(a, dtype=np.float64)
            b = np.asarray(b, dtype=np.float64)
            count = max(2, int(np.ceil(float(np.max(np.abs(b - a))) / 0.08)))
            for k in range(1, count + 1):
                waypoints.append(a + (b - a) * (k / count))
        return self.execute(np.asarray(waypoints))

    def plan_and_execute(self, T_target_scene: np.ndarray, *, holding: bool) -> bool:
        plant = self.ad.native_env
        T_base = scene_to_base(self.ad, T_target_scene)
        q_goal = self.ik(T_base)
        if q_goal is None:
            print("  plan_and_execute: target IK failed", flush=True)
            return False
        base_qpos = np.asarray(plant.data.qpos, dtype=np.float64).copy()
        self.planner.sync_mocap(plant.data)
        path = self.planner.plan(self.current_joints(), q_goal, base_qpos, holding=holding)
        if path is None:
            print(f"  plan_and_execute: no collision-free path "
                  f"({self.planner.collision_checks} checks)", flush=True)
            return False
        print(f"  plan_and_execute: {len(path)} waypoints, "
              f"{self.planner.collision_checks} collision checks", flush=True)
        return self.execute_path(path)

    def ik(self, T_base: np.ndarray) -> np.ndarray | None:
        plant = self.ad.native_env
        outcome = self.ad._kinematics.solve(
            T_base[:3, 3], T_base[:3, :3], seed_qpos=np.asarray(plant.data.qpos, float).copy()
        )
        return outcome.joint_positions if outcome.ok else None

    def execute(self, target_q: np.ndarray, *, seconds: float = 1.6) -> bool:
        if np.asarray(target_q).ndim == 2:
            waypoints = np.asarray(target_q, dtype=np.float64)
        else:
            steps = max(8, int(round(seconds / self.ad.control_period_s)))
            waypoints = np.linspace(self.current_joints(), np.asarray(target_q, float), steps)
        trajectory = Trajectory(
            joint_positions=waypoints,
            dt_s=self.ad.control_period_s,
            joint_names=LEFT_JOINT_NAMES,
            planner="scripted_gate",
            collision_aware=False,
            expected_start=self.ad.get_robot_state(),
            arm="primary",
            embodiment="tabletop_s2",
        )
        return bool(self.ad.execute_trajectory(trajectory).ok)

    def move_tcp_linear(self, T_target_scene: np.ndarray, *, steps: int = 18) -> bool:
        from scipy.spatial.transform import Rotation, Slerp

        plant = self.ad.native_env
        T0 = tcp_pose(self.ad)
        T1 = scene_to_base(self.ad, T_target_scene)
        p0, p1 = T0[:3, 3], T1[:3, 3]
        q0 = Rotation.from_matrix(T0[:3, :3])
        q1 = Rotation.from_matrix(T1[:3, :3])
        if np.dot(q0.as_quat(), q1.as_quat()) < 0:
            q1 = Rotation.from_quat(-q1.as_quat())
        slerp = Slerp([0.0, 1.0], Rotation.concatenate([q0, q1]))
        seed = np.asarray(plant.data.qpos, dtype=np.float64).copy()
        waypoints = []
        for s in np.linspace(0.0, 1.0, steps):
            T = np.eye(4)
            T[:3, :3] = slerp(float(s)).as_matrix()
            T[:3, 3] = p0 + float(s) * (p1 - p0)
            outcome = self.ad._kinematics.solve(T[:3, 3], T[:3, :3], seed_qpos=seed)
            if not outcome.ok:
                print(f"  move_tcp_linear: IK failed at {s:.2f} "
                      f"(pos {1000*outcome.position_error_m:.1f} mm, "
                      f"rot {np.degrees(outcome.rotation_error_rad):.1f} deg)", flush=True)
                return False
            for name, value in zip(LEFT_JOINT_NAMES, outcome.joint_positions):
                seed[plant.model.joint(name).qposadr[0]] = value
            waypoints.append(outcome.joint_positions)
        result = self.ad.execute_trajectory(Trajectory(
            joint_positions=np.asarray(waypoints),
            dt_s=self.ad.control_period_s,
            joint_names=LEFT_JOINT_NAMES,
            planner="scripted_gate",
            collision_aware=False,
            expected_start=self.ad.get_robot_state(),
            arm="primary",
            embodiment="tabletop_s2",
        ))
        if not result.ok:
            print(f"  move_tcp_linear: execution failed {result.status} "
                  f"final={ {k: round(float(v), 4) for k, v in result.final_errors.items()} }", flush=True)
        return bool(result.ok)

    def stances(self, target_scene: np.ndarray) -> list[tuple[float, float, float]]:
        bx, by, _ = self.ad.get_base_pose()
        u = unit(np.array([target_scene[0, 3] - bx, target_scene[1, 3] - by, 0.0]))
        yaw = math.atan2(u[1], u[0])
        out = []
        for d in (0.48, 0.42, 0.54, 0.36, 0.30):
            x = target_scene[0, 3] - d * u[0]
            y = target_scene[1, 3] - d * u[1]
            if self.ad._desk_contains(x, y):
                continue
            out.append((x, y, yaw))
        return out

    def _ik_prefilter(self, stance, lifter: float, T_base_scene: np.ndarray) -> bool:
        plant = self.ad.native_env
        T_base = np.linalg.inv(pose2(*stance)) @ T_base_scene
        seed = np.asarray(plant.data.qpos, dtype=np.float64).copy()
        for name in ("lifter_pitch_1_joint", "lifter_pitch_2_joint", "lifter_pitch_3_joint"):
            seed[plant.model.joint(name).qposadr[0]] = lifter
        outcome = self.ad._kinematics.solve(T_base[:3, 3], T_base[:3, :3], seed_qpos=seed)
        return bool(outcome.ok)

    def select_stance(self, T_final_scene: np.ndarray, T_pre_scene: np.ndarray | None = None):
        """First (stance, lifter) whose IK reaches the final pose (and the pre pose)."""
        candidates = [(stance, float(LIFTER_WORK)) for stance in self.stances(T_final_scene)]
        candidates.append((self.ad.get_base_pose(), float(LIFTER_WORK)))
        for stance, lifter in candidates:
            if not self._ik_prefilter(stance, lifter, T_final_scene):
                continue
            if T_pre_scene is not None and not self._ik_prefilter(stance, lifter, T_pre_scene):
                continue
            return stance, lifter
        return None

    def drive_to(self, stance, lifter: float) -> bool:
        if abs(lifter - self.ad._current_lifter()) > 1e-6:
            self.ad.move_torso(np.full(3, lifter))
        if np.allclose(stance, self.ad.get_base_pose()):
            return True
        result = self.ad.navigate_to_pose(*stance)
        if not result.ok:
            print(f"  drive failed: {result.error} pose={np.round(self.ad.get_base_pose(), 2).tolist()}",
                  flush=True)
            return False
        return True

    def approach_for(self, T_final_scene: np.ndarray, T_pre_scene: np.ndarray) -> bool:
        chosen = self.select_stance(T_final_scene, T_pre_scene)
        if chosen is None:
            print(f"  no stance reaches both poses", flush=True)
            return False
        stance, lifter = chosen
        print(f"  stance={np.round(stance, 2).tolist()} lifter={lifter:.2f}", flush=True)
        if not self.drive_to(stance, lifter):
            return False
        return self.plan_and_execute(T_pre_scene, holding=False)

    # ------------------------------------------------------------------ stages
    def grasp(self, disk_scene: np.ndarray, label: str = "grasp") -> bool:
        up = np.array([0.0, 0.0, 1.0])
        b = self.ad.get_base_pose()
        rotation, z = grasp_orientation(b[:2], disk_scene[:3, 3], up)
        T = np.eye(4)
        T[:3, :3] = rotation
        T[:3, 3] = disk_scene[:3, 3] + z * TCP_PAST_CENTRE_M
        T_pre = T.copy()
        T_pre[:3, 3] -= z * 0.08
        self.ad.set_gripper(1.0)  # open
        if not self.approach_for(T, T_pre):
            print(f"  [{label}] no reachable approach", flush=True)
            return False
        if not self.move_tcp_linear(T, steps=10):
            q_final = self.ik(scene_to_base(self.ad, T))
            entry_ok = q_final is not None and self.execute(q_final, seconds=0.8)
            if not entry_ok:
                # The jaw rides the desk at the grasp height, so the wrist-roll servo can
                # saturate; the pads are still around the rim. Accept the entry when the
                # tool is within closing tolerance, then verify the grip by closing.
                from scipy.spatial.transform import Rotation

                T_target = scene_to_base(self.ad, T)
                actual = tcp_pose(self.ad)
                pos_err = float(np.linalg.norm(actual[:3, 3] - T_target[:3, 3]))
                rot_err = float(
                    Rotation.from_matrix(actual[:3, :3] @ T_target[:3, :3].T).magnitude()
                )
                if pos_err > 0.02 or rot_err > 0.25:
                    print(f"  [{label}] axial entry move failed "
                          f"(pos {1000*pos_err:.1f} mm, rot {np.degrees(rot_err):.1f} deg)",
                          flush=True)
                    return False
                print(f"  [{label}] entry lag tolerated "
                      f"(pos {1000*pos_err:.1f} mm, rot {np.degrees(rot_err):.1f} deg)", flush=True)
        self.ad.set_gripper(0.0)  # close
        ok = held(self.ad)
        print(f"  [{label}] closed jaw={self.ad.native_env.jaw_position():.4f} held={ok}", flush=True)
        return ok

    def lift(self, dz: float = 0.12, label: str = "lift") -> bool:
        T = base_to_scene(self.ad, tcp_pose(self.ad))
        T[2, 3] += dz
        ok = self.move_tcp_linear(T, steps=16)
        print(f"  [{label}] held={held(self.ad)}", flush=True)
        return ok and held(self.ad)

    def place(self, seat_pose_scene: np.ndarray, tcp_from_disk: np.ndarray, label: str) -> bool:
        target_scene = seat_pose_scene @ np.linalg.inv(tcp_from_disk)
        pre_scene = target_scene.copy()
        pre_scene[2, 3] += 0.10
        chosen = self.select_stance(target_scene, pre_scene)
        if chosen is None:
            print(f"  [{label}] no stance reaches the seat pose", flush=True)
            return False
        stance, lifter = chosen
        print(f"  [{label}] stance={np.round(stance, 2).tolist()}", flush=True)
        if not self.drive_to(stance, lifter):
            return False
        if not self.plan_and_execute(pre_scene, holding=True):
            print(f"  [{label}] transit failed", flush=True)
            return False
        if not self.move_tcp_linear(target_scene, steps=14):
            print(f"  [{label}] descent failed", flush=True)
            return False
        self.ad.set_gripper(1.0)  # open
        print(f"  [{label}] released held={held(self.ad)}", flush=True)
        retreat = base_to_scene(self.ad, tcp_pose(self.ad))
        retreat[2, 3] += 0.10
        self.move_tcp_linear(retreat, steps=10)
        return True

    def insert(self, seat_pose_scene: np.ndarray, tcp_from_disk: np.ndarray,
               normal_scene: np.ndarray, label: str) -> bool:
        target_scene = seat_pose_scene @ np.linalg.inv(tcp_from_disk)
        normal = unit(normal_scene)
        pre_scene = target_scene.copy()
        pre_scene[:3, 3] += normal * 0.10
        chosen = self.select_stance(target_scene, pre_scene)
        if chosen is None:
            print(f"  [{label}] no stance reaches the insert pose", flush=True)
            return False
        stance, lifter = chosen
        print(f"  [{label}] stance={np.round(stance, 2).tolist()}", flush=True)
        if not self.drive_to(stance, lifter):
            return False
        if not self.plan_and_execute(pre_scene, holding=True):
            print(f"  [{label}] transit failed", flush=True)
            return False
        if not self.move_tcp_linear(target_scene, steps=14):
            print(f"  [{label}] insertion move failed", flush=True)
            return False
        self.ad.set_gripper(1.0)  # open
        print(f"  [{label}] released held={held(self.ad)}", flush=True)
        retreat = base_to_scene(self.ad, tcp_pose(self.ad))
        retreat[:3, 3] += normal * 0.08
        self.move_tcp_linear(retreat, steps=10)
        return True


def run(case: int, replicate: int, sensors: str) -> int:
    registry = TabletopS2TaskRegistry()
    metadata = registry.resolve("front45_20", case)
    adapter = TabletopS2Adapter(registry=registry, sensors=sensors, replicate=replicate)
    try:
        observation = adapter.reset(metadata, replicate)
        print(f"reset case={case} replicate={replicate} sensors={sensors} "
              f"cam={tuple(observation.cameras['s2_head_rgbd'].rgb.shape)} "
              f"desk={np.round(adapter.desk_bounds(), 3).tolist()}", flush=True)
        seats = adapter._seats
        rotary_scene = np.asarray(seats["rotary"].pose, float)
        spindle_scene = np.asarray(seats["spindle"].pose, float)
        spindle_normal = np.asarray(seats["spindle"].face[:3, 2], float)
        policy = ScriptedPolicy(adapter)
        disk_scene = base_to_scene(adapter, disk_pose(adapter))
        print("disk:", np.round(disk_scene[:3, 3], 3), " rotary:", np.round(rotary_scene[:3, 3], 3),
              " spindle:", np.round(spindle_scene[:3, 3], 3), flush=True)
        if not policy.grasp(disk_scene, "grasp"):
            return 1
        if not policy.lift(0.12):
            return 1
        tcp_from_disk = np.linalg.inv(tcp_pose(adapter)) @ disk_pose(adapter)
        if not policy.place(rotary_scene, tcp_from_disk, "rotary_place"):
            return 1
        adapter._settle(0.4)
        print("  rotary latched:", adapter._rotary_ok, flush=True)
        # Re-grasp the resting casting: refresh the grasp transform from the new state.
        disk_now = base_to_scene(adapter, disk_pose(adapter))
        if not policy.grasp(disk_now, "regrasp"):
            return 1
        if not policy.lift(0.10):
            return 1
        tcp_from_disk = np.linalg.inv(tcp_pose(adapter)) @ disk_pose(adapter)
        if not policy.insert(spindle_scene, tcp_from_disk, spindle_normal, "spindle_insert"):
            return 1
        ok = adapter.check_success()
        print("check_success:", ok, flush=True)
        print("  diagnostics:", {k: adapter.success_diagnostics.get(k)
                                for k in ("rotary", "spindle")}, flush=True)
        return 0 if ok else 1
    finally:
        adapter.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", type=int, default=0)
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--sensors", choices=("ideal", "realistic"), default="ideal")
    args = ap.parse_args()
    return run(args.case, args.replicate, args.sensors)


if __name__ == "__main__":
    raise SystemExit(main())
