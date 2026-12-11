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

import time

import numpy as np
from scipy.spatial import cKDTree

from cap_harness.tabletop_s2.codec import LEFT_JOINT_NAMES
from cap_harness.tabletop_s2.kinematics import LIFTER_COMMAND_LIMIT_RAD, LIFTER_JOINT_NAMES

JOINTS_10 = tuple(LEFT_JOINT_NAMES) + tuple(LIFTER_JOINT_NAMES)
TORSO_SUM_MAX_RAD = LIFTER_COMMAND_LIMIT_RAD
MEASURED_START_TOL_RAD = 1e-5
HOSE_SURFACE_TOL_M = 0.003
ENV_CLEARANCE_M = 0.005
SELF_CLEARANCE_M = 0.002
PATH_RESOLUTION_RAD = 0.02
PLANNING_TIMEOUT_S = 15.0


class PlanningDeadlineExceeded(TimeoutError):
    """The planning operation exhausted its wall-clock budget."""


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise PlanningDeadlineExceeded("10-DoF collision planning exceeded its wall-clock budget")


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
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        # Compact kinematic fixtures may give the controlled joints separate roots.
        self._robot = ({base} if base >= 0 else
                       {int(model.jnt_bodyid[model.joint(name).id]) for name in JOINTS_10})
        for body_id in range(1, model.nbody):
            if int(model.body_parentid[body_id]) in self._robot:
                self._robot.add(body_id)
        self._collision_checks = 0
        self.failure_reason: str | None = None
        self._observed = None
        self._pad_geoms = {i for i in range(model.ngeom)
                           if (model.geom(i).name or "").startswith(("vpad_negative", "vpad_positive"))}
        self._robot_geoms = self._collision_geoms(self._robot)
        self._part_geoms = self._collision_geoms({self._part})
        self._visual_hoses = tuple(
            i for i in range(model.ngeom)
            if model.geom_bodyid[i] in self._robot
            and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE
            and not (model.geom_contype[i] or model.geom_conaffinity[i])
            and model.geom(i).name.startswith("observed_air_hose_")
        )

    def _collision_geoms(self, bodies: set[int]) -> np.ndarray:
        model = self.model
        return np.flatnonzero(
            np.isin(model.geom_bodyid, tuple(bodies)) & (model.geom_contype | model.geom_conaffinity != 0)
        )

    def use_observed_scene(self, points: np.ndarray, start_qpos: np.ndarray, *, holding: bool) -> None:
        """Use RGB-D obstacles instead of simulator station collisions."""
        data = self._data
        data.qpos[:] = start_qpos
        self._mj.mj_kinematics(self.model, data)
        points = np.asarray(points, dtype=float)
        tree = cKDTree(points)
        robot_visible = self._robot_geoms
        if holding:
            robot_visible = np.concatenate((robot_visible, self._part_geoms))
        visible_indices = self._observed_hits(tree, robot_visible, 0.006, collect=True)
        keep = np.ones(len(points), dtype=bool)
        keep[visible_indices] = False
        # Check the calibrated capsule surface, not its broad box. This geometry
        # is an encoder-driven self mask and does not become a collision body.
        for geom in self._visual_hoses:
            center = data.geom_xpos[geom]
            radius, half_length = self.model.geom_size[geom, :2]
            nearby = np.asarray(tree.query_ball_point(center, half_length + radius + HOSE_SURFACE_TOL_M),
                                dtype=np.intp)
            axis = data.geom_xmat[geom].reshape(3, 3)[:, 2]
            offset = points[nearby] - center
            along = np.clip(offset @ axis, -half_length, half_length)
            surface_gap = np.abs(np.linalg.norm(offset - along[:, None] * axis, axis=1) - radius)
            keep[nearby[surface_gap <= HOSE_SURFACE_TOL_M]] = False
        self._observed = cKDTree(points[keep])

    def _observed_hits(self, tree, geoms, clearance, *, collect=False):
        data, model = self._data, self.model
        rotation = data.geom_xmat[geoms].reshape(-1, 3, 3)
        center = data.geom_xpos[geoms] + np.einsum("nij,nj->ni", rotation, model.geom_aabb[geoms, :3])
        half = model.geom_aabb[geoms, 3:] + clearance
        neighbors = tree.query_ball_point(center, np.linalg.norm(half, axis=1))
        found = []
        for origin, axes, extent, ids in zip(center, rotation, half, neighbors):
            if not ids:
                continue
            inside = np.all(np.abs((tree.data[ids] - origin) @ axes) <= extent, axis=1)
            if np.any(inside):
                if not collect:
                    return True
                found.extend(np.asarray(ids)[inside])
        return found if collect else False

    # ------------------------------------------------------------------ validity
    def valid(self, q10: np.ndarray) -> bool:
        q10 = np.asarray(q10, dtype=np.float64)
        if q10.shape != (10,) or not np.all(np.isfinite(q10)):
            return False
        if np.any(q10 < self._lo) or np.any(q10 > self._hi):
            return False
        return bool(abs(float(np.sum(q10[7:10]))) <= TORSO_SUM_MAX_RAD + MEASURED_START_TOL_RAD)

    def measured_start(self, q10: np.ndarray) -> np.ndarray | None:
        """Normalize encoder overshoot at an individual joint stop for the first command."""
        q10 = np.asarray(q10, dtype=np.float64)
        if q10.shape != (10,) or not np.all(np.isfinite(q10)):
            return None
        bounded = np.clip(q10, self._lo, self._hi)
        if np.max(np.abs(q10 - bounded)) > MEASURED_START_TOL_RAD or not self.valid(bounded):
            return None
        if abs(float(np.sum(q10[7:10]))) > TORSO_SUM_MAX_RAD + MEASURED_START_TOL_RAD:
            return None
        return bounded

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
            geom1, geom2 = map(int, contact.geom)
            body1 = int(self.model.geom_bodyid[geom1])
            body2 = int(self.model.geom_bodyid[contact.geom[1]])
            robot1, robot2 = body1 in self._robot, body2 in self._robot
            part1, part2 = body1 == self._part, body2 == self._part
            carries = holding and (part1 or part2)
            limit = (self.clearance_m if clearance_m is None else float(clearance_m)) \
                if (robot1 or robot2) else 0.0
            # The carried/contacted casting is allowed to touch the robot; anything else
            # closer than the clearance is a hit.
            if self._observed is not None and not (
                (robot1 and robot2) or (holding and carries and (robot1 or robot2))
            ):
                continue
            if robot1 and robot2:
                if float(contact.dist) > -SELF_CLEARANCE_M:
                    continue
                return True
            if robot1 or robot2:
                if part1 or part2:
                    if holding and (geom2 if part1 else geom1) in self._pad_geoms:
                        continue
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
        if self._observed is not None:
            geoms = np.concatenate((self._robot_geoms, self._part_geoms)) if holding else self._robot_geoms
            return self._observed_hits(self._observed, geoms, self.clearance_m)
        return False

    # ------------------------------------------------------------------ planning
    def _checked_collision(self, q, base_qpos, holding, deadline):
        _check_deadline(deadline)
        hit = self.collides(q, base_qpos, holding=holding)
        _check_deadline(deadline)
        return hit

    def _segment_free(self, qa, qb, base_qpos, holding, resolution: float = PATH_RESOLUTION_RAD,
                      *, deadline: float | None = None) -> bool:
        distance = float(np.max(np.abs(np.asarray(qb) - np.asarray(qa))))
        steps = max(2, int(np.ceil(distance / resolution)))
        for k in range(1, steps + 1):
            q = np.asarray(qa) + (np.asarray(qb) - np.asarray(qa)) * (k / steps)
            if not self.valid(q) or self._checked_collision(q, base_qpos, holding, deadline):
                return False
        return True

    def densify(self, path, base_qpos, *, holding: bool,
                resolution: float = PATH_RESOLUTION_RAD, deadline: float | None = None) -> list[np.ndarray]:
        """Resample the path so every executed frame is a frame the planner validated."""
        out = [np.asarray(path[0], dtype=np.float64)]
        if not self.valid(out[0]):
            raise ValueError("invalid first command")
        for a, b in zip(path[:-1], path[1:]):
            a = np.asarray(a, dtype=np.float64)
            b = np.asarray(b, dtype=np.float64)
            steps = max(1, int(np.ceil(float(np.max(np.abs(b - a))) / resolution)))
            for k in range(1, steps + 1):
                q = b if k == steps else a + (b - a) * (k / steps)
                if not self.valid(q) or self._checked_collision(q, base_qpos, holding, deadline):
                    raise ValueError(f"densified frame collides / invalid at {k}/{steps}")
                out.append(q)
        return out

    def plan(self, q_start, q_goal, base_qpos, *, holding: bool = False,
             lock_lifter: bool = False,
             max_iters: int = 2200, step: float = 0.15, goal_bias: float = 0.15,
             shortcut_iters: int = 120, deadline: float | None = None) -> list[np.ndarray] | None:
        """Plan within a wall-clock budget, leaving the reason available on failure."""
        self._collision_checks = 0
        self.failure_reason = None
        if deadline is None:
            deadline = time.monotonic() + PLANNING_TIMEOUT_S
        try:
            return self._plan(q_start, q_goal, base_qpos, holding, lock_lifter,
                              max_iters, step, goal_bias, shortcut_iters, deadline)
        except PlanningDeadlineExceeded:
            self.failure_reason = "planning_timeout"
            return None

    def _plan(self, q_start, q_goal, base_qpos, holding, lock_lifter,
              max_iters, step, goal_bias, shortcut_iters, deadline):
        _check_deadline(deadline)
        measured = np.asarray(q_start, dtype=np.float64)
        q_start = self.measured_start(measured)
        q_goal = np.asarray(q_goal, dtype=np.float64)
        if q_start is None or not self.valid(q_goal):
            self.failure_reason = "invalid_joint_target"
            return None
        if lock_lifter and not np.array_equal(q_start[7:10], q_goal[7:10]):
            self.failure_reason = "invalid_joint_target"
            return None
        # A sub-resolution correction still checks both ends, including the
        # measured pose with the original payload attachment.
        if (self._checked_collision(measured, base_qpos, holding, deadline)
                or (not np.array_equal(q_start, measured)
                    and self._checked_collision(q_start, base_qpos, holding, deadline))):
            self.failure_reason = "start_in_collision"
            return None
        if self._checked_collision(q_goal, base_qpos, holding, deadline):
            self.failure_reason = "goal_in_collision"
            return None
        if self._segment_free(q_start, q_goal, base_qpos, holding, deadline=deadline):
            return [q_start, q_goal]
        nodes = [q_start]
        parents = [-1]
        for _ in range(max_iters):
            _check_deadline(deadline)
            if self._rng.random() < goal_bias:
                target = q_goal
            else:
                target = self._rng.uniform(self._lo, self._hi)
                if lock_lifter:
                    target[7:10] = q_start[7:10]
                else:
                    total = abs(float(target[7:10].sum()))
                    if total > TORSO_SUM_MAX_RAD:
                        target[7:10] *= TORSO_SUM_MAX_RAD / total
            nearest = min(range(len(nodes)), key=lambda i: float(np.max(np.abs(nodes[i] - target))))
            direction = target - nodes[nearest]
            scale = float(np.max(np.abs(direction)))
            if scale < 1e-6:
                continue
            q_new = nodes[nearest] + direction * min(1.0, step / scale)
            q_new = np.clip(q_new, self._lo, self._hi)
            if not self.valid(q_new):
                continue
            if not self._segment_free(nodes[nearest], q_new, base_qpos, holding, deadline=deadline):
                continue
            nodes.append(q_new)
            parents.append(nearest)
            if self._segment_free(q_new, q_goal, base_qpos, holding, deadline=deadline):
                nodes.append(q_goal)
                parents.append(len(nodes) - 2)
                break
        else:
            self.failure_reason = "no_path"
            return None
        path = [nodes[-1]]
        index = parents[-1]
        while index >= 0:
            path.append(nodes[index])
            index = parents[index]
        path.reverse()
        return self._shortcut(path, base_qpos, holding, shortcut_iters, deadline)

    def _shortcut(self, path, base_qpos, holding, iterations, deadline):
        if len(path) <= 2:
            return path
        path = list(path)
        for _ in range(iterations):
            _check_deadline(deadline)
            i = int(self._rng.integers(0, len(path) - 2))
            j = int(self._rng.integers(i + 1, len(path)))
            if j - i <= 1:
                continue
            if self._segment_free(path[i], path[j], base_qpos, holding, deadline=deadline):
                path = path[: i + 1] + path[j:]
        return path

    @property
    def collision_checks(self) -> int:
        return self._collision_checks
