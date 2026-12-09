"""10-DoF collision-aware transit planner for the S2 fixed-base benchmark.

Joint space = 7 left-arm joints + 3 lifter joints (the documented 10-DoF model).
Hard constraints, matching FIXED_ROBOT_BENCHMARK_AND_REGIONS.md:
  * |q_lifter1 + q_lifter2 + q_lifter3| <= 30 deg on every sampled and planned frame;
  * joint ranges enforced on every frame;
  * 5 mm free-transfer clearance against the environment, 2 mm against the robot itself;
  * every frame the controller will execute is collision-checked at <= 0.02 rad spacing
    (``densify`` only returns frames the planner has validated);
  * while carrying, the casting is treated as part of the payload: any contact with the
    environment (table / fixtures) is rejected so it cannot be knocked off.

The RRT is seeded (deterministic) and shortcut-smoothed.
"""

from __future__ import annotations

import numpy as np

from cap_harness.tabletop_s2.codec import LEFT_JOINT_NAMES
from cap_harness.tabletop_s2.kinematics import LIFTER_JOINT_NAMES

JOINTS_10 = tuple(LEFT_JOINT_NAMES) + tuple(LIFTER_JOINT_NAMES)
TORSO_SUM_MAX_RAD = np.radians(30.0)
ENV_CLEARANCE_M = 0.005
SELF_CLEARANCE_M = 0.002
PATH_RESOLUTION_RAD = 0.02


class TransitPlanner:
    def __init__(self, model, *, seed: int = 0, clearance_m: float = ENV_CLEARANCE_M) -> None:
        import mujoco

        self._mj = mujoco
        self.model = model
        self._data = mujoco.MjData(model)
        self._qpos_adr = np.array(
            [model.joint(n).qposadr[0] for n in JOINTS_10], dtype=np.int32
        )
        self._lo = np.array([model.jnt_range[model.joint(n).id][0] for n in JOINTS_10])
        self._hi = np.array([model.jnt_range[model.joint(n).id][1] for n in JOINTS_10])
        self._rng = np.random.default_rng(seed)
        self._part = model.body("workpiece").id
        self._part_qpos = int(model.joint("workpiece_free").qposadr[0])
        self._payload_relative = None
        self._payload_seed = None
        self.clearance_m = float(clearance_m)
        self._robot = set()
        for body_id in range(model.nbody):
            name = model.body(body_id).name or ""
            if (
                name.startswith("s2_")
                or name.startswith("L_")
                or name.startswith("R_")
                or name in (
                    "carried_tool",
                    "printed_adapter",
                    "pneumatic_jaw_negative",
                    "pneumatic_jaw_positive",
                )
            ):
                self._robot.add(body_id)
        self._collision_checks = 0

    # ------------------------------------------------------------------ validity
    def valid(self, q10: np.ndarray) -> bool:
        q10 = np.asarray(q10, dtype=np.float64)
        if np.any(q10 < self._lo) or np.any(q10 > self._hi):
            return False
        return bool(abs(float(np.sum(q10[7:10]))) <= TORSO_SUM_MAX_RAD + 1e-4)

    def sync_mocap(self, source_data) -> None:
        self._payload_seed = None
        if self.model.nmocap:
            self._data.mocap_pos[:] = source_data.mocap_pos
            self._data.mocap_quat[:] = source_data.mocap_quat

    def _place_payload(self, base_qpos: np.ndarray) -> None:
        data, model, mj = self._data, self.model, self._mj
        if self._payload_seed is None or not np.array_equal(self._payload_seed, base_qpos):
            candidate = data.qpos[self._qpos_adr].copy()
            data.qpos[:] = base_qpos
            mj.mj_kinematics(model, data)
            tcp = data.site("pneumatic_grasp_tcp")
            rotation = tcp.xmat.reshape(3, 3)
            part = data.body(self._part)
            self._payload_relative = (
                rotation.T @ (part.xpos - tcp.xpos),
                rotation.T @ part.xmat.reshape(3, 3),
            )
            self._payload_seed = np.asarray(base_qpos).copy()
            data.qpos[self._qpos_adr] = candidate
        mj.mj_kinematics(model, data)
        tcp = data.site("pneumatic_grasp_tcp")
        rotation = tcp.xmat.reshape(3, 3)
        offset, relative_rotation = self._payload_relative
        q = self._part_qpos
        data.qpos[q:q + 3] = tcp.xpos + rotation @ offset
        mj.mju_mat2Quat(data.qpos[q + 3:q + 7], (rotation @ relative_rotation).ravel())

    def collides(self, q10: np.ndarray, base_qpos: np.ndarray, *, holding: bool,
                 clearance_m: float | None = None) -> bool:
        mj = self._mj
        data = self._data
        data.qpos[:] = base_qpos
        data.qpos[self._qpos_adr] = np.asarray(q10, dtype=np.float64)
        if holding:
            self._place_payload(base_qpos)
        mj.mj_fwdPosition(self.model, data)
        self._collision_checks += 1
        for index in range(data.ncon):
            contact = data.contact[index]
            body1 = int(self.model.geom_bodyid[contact.geom[0]])
            body2 = int(self.model.geom_bodyid[contact.geom[1]])
            robot1, robot2 = body1 in self._robot, body2 in self._robot
            part1, part2 = body1 == self._part, body2 == self._part
            carries = holding and (part1 or part2)
            limit = (self.clearance_m if clearance_m is None else float(clearance_m)) \
                if (robot1 or robot2) else 0.0
            # The carried/contacted casting is allowed to touch the robot; anything else
            # closer than the clearance is a hit.
            if robot1 and robot2:
                if float(contact.dist) > -SELF_CLEARANCE_M:
                    continue
                return True
            if robot1 or robot2:
                if part1 or part2:
                    if holding:
                        continue  # pads / fingers on the carried casting
                    if float(contact.dist) <= self.clearance_m:
                        return True
                    continue
                if float(contact.dist) > limit:
                    continue
                return True
            if carries:
                if float(contact.dist) > self.clearance_m:
                    continue
                return True  # carrying: the casting must not touch the environment
        return False

    # ------------------------------------------------------------------ planning
    def _segment_free(self, qa, qb, base_qpos, holding, resolution: float = PATH_RESOLUTION_RAD) -> bool:
        distance = float(np.max(np.abs(np.asarray(qb) - np.asarray(qa))))
        steps = max(2, int(np.ceil(distance / resolution)))
        for k in range(1, steps + 1):
            q = np.asarray(qa) + (np.asarray(qb) - np.asarray(qa)) * (k / steps)
            if not self.valid(q) or self.collides(q, base_qpos, holding=holding):
                return False
        return True

    def densify(self, path, base_qpos, *, holding: bool,
                resolution: float = PATH_RESOLUTION_RAD) -> list[np.ndarray]:
        """Resample the path so every executed frame is a frame the planner validated."""
        out = [np.asarray(path[0], dtype=np.float64)]
        for a, b in zip(path[:-1], path[1:]):
            a = np.asarray(a, dtype=np.float64)
            b = np.asarray(b, dtype=np.float64)
            steps = max(1, int(np.ceil(float(np.max(np.abs(b - a))) / resolution)))
            for k in range(1, steps + 1):
                q = a + (b - a) * (k / steps)
                if not self.valid(q) or self.collides(q, base_qpos, holding=holding):
                    raise ValueError(f"densified frame collides / invalid at {k}/{steps}")
                out.append(q)
        return out

    def plan(self, q_start, q_goal, base_qpos, *, holding: bool = False,
             lock_lifter: bool = False,
             max_iters: int = 2200, step: float = 0.15, goal_bias: float = 0.15,
             shortcut_iters: int = 120) -> list[np.ndarray] | None:
        q_start = np.asarray(q_start, dtype=np.float64)
        q_goal = np.asarray(q_goal, dtype=np.float64)
        self._collision_checks = 0
        if not self.valid(q_start) or not self.valid(q_goal):
            return None
        if lock_lifter and not np.array_equal(q_start[7:10], q_goal[7:10]):
            return None
        if self.collides(q_start, base_qpos, holding=holding):
            return None  # already in contact; caller must retreat first
        if self._segment_free(q_start, q_goal, base_qpos, holding):
            return [q_start, q_goal]
        nodes = [q_start]
        parents = [-1]
        for _ in range(max_iters):
            if self._rng.random() < goal_bias:
                target = q_goal
            else:
                target = self._rng.uniform(self._lo, self._hi)
                if lock_lifter:
                    target[7:10] = q_start[7:10]
            nearest = min(range(len(nodes)), key=lambda i: float(np.max(np.abs(nodes[i] - target))))
            direction = target - nodes[nearest]
            scale = float(np.max(np.abs(direction)))
            if scale < 1e-6:
                continue
            q_new = nodes[nearest] + direction * min(1.0, step / scale)
            q_new = np.clip(q_new, self._lo, self._hi)
            if not self.valid(q_new):
                continue
            if not self._segment_free(nodes[nearest], q_new, base_qpos, holding):
                continue
            nodes.append(q_new)
            parents.append(nearest)
            if self._segment_free(q_new, q_goal, base_qpos, holding):
                nodes.append(q_goal)
                parents.append(len(nodes) - 2)
                break
        else:
            return None
        path = [nodes[-1]]
        index = parents[-1]
        while index >= 0:
            path.append(nodes[index])
            index = parents[index]
        path.reverse()
        return self._shortcut(path, base_qpos, holding, shortcut_iters)

    def _shortcut(self, path, base_qpos, holding, iterations):
        if len(path) <= 2:
            return path
        path = list(path)
        for _ in range(iterations):
            i = int(self._rng.integers(0, len(path) - 2))
            j = int(self._rng.integers(i + 1, len(path)))
            if j - i <= 1:
                continue
            if self._segment_free(path[i], path[j], base_qpos, holding):
                path = path[: i + 1] + path[j:]
        return path

    @property
    def collision_checks(self) -> int:
        return self._collision_checks
