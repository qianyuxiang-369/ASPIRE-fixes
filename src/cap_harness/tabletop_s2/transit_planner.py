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
PLANNING_TIMEOUT_S = 25.0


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
        self._seed = seed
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
        self.last_collision_cause: str | None = None
        self._observed = None
        self._under_desk_box: tuple[np.ndarray, np.ndarray] | None = None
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
        visible_indices = list(self._observed_hits(tree, robot_visible, 0.006, collect=True))
        if holding:
            visible_indices.extend(self._observed_hits(tree, self._part_geoms, 0.006, collect=True))
            # Under realistic stereo/hand-eye noise, rim/fin sidewall points of the held
            # casting can scatter 6–11 mm off the nominal CAD AABB and cause spurious
            # self-hits on breakaway/lift/spindle approach. Mask up to 11 mm only for
            # points >= 1 mm above the casting's bottom face so the supporting desk or
            # fixture surface beneath the casting is never over-masked.
            part_extra = self._observed_hits(tree, self._part_geoms, 0.011, collect=True)
            if part_extra:
                part_body = data.body(self._part)
                part_pos = part_body.xpos
                part_z = part_body.xmat.reshape(3, 3)[:, 2]
                extra_arr = np.asarray(part_extra, dtype=np.intp)
                local_z = (points[extra_arr] - part_pos) @ part_z
                visible_indices.extend(extra_arr[local_z > -0.0115].tolist())
        keep = np.ones(len(points), dtype=bool)
        if visible_indices:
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
        # Exclude the occluded solid volume beneath the observed horizontal tabletop
        # (e.g. desk cabinet) using only the public RGB-D surface points.
        obs_pts = points[keep]
        self._under_desk_box = None
        if len(obs_pts) >= 150:
            x, y, z = obs_pts.T
            slab = obs_pts[
                (x > 0.30) & (x < 0.95) & (np.abs(y) < 0.55) & (z > 0.65) & (z < 0.95)
            ]
            if len(slab) >= 150:
                bins, counts = np.unique(np.round(slab[:, 2] / 0.004), return_counts=True)
                mode_z = 0.004 * float(bins[counts.argmax()])
                band = slab[np.abs(slab[:, 2] - mode_z) < 0.012]
                if len(band) >= 100:
                    lo = np.array(
                        [
                            float(np.percentile(band[:, 0], 1)) - 0.03,
                            float(np.percentile(band[:, 1], 1)) - 0.08,
                            -0.5,
                        ],
                        dtype=np.float64,
                    )
                    hi = np.array(
                        [
                            float(np.percentile(band[:, 0], 99)) + 0.05,
                            float(np.percentile(band[:, 1], 99)) + 0.08,
                            float(np.median(band[:, 2])) - 0.045,
                        ],
                        dtype=np.float64,
                    )
                    self._under_desk_box = (lo, hi)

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
                 clearance_m: float | None = None, contact_phase: bool = False) -> bool:
        mj = self._mj
        data = self._data
        data.qpos[:] = base_qpos
        data.qpos[self._qpos_adr] = np.asarray(q10, dtype=np.float64)
        if holding:
            self._place_payload(base_qpos)
        mj.mj_fwdPosition(self.model, data)
        self._collision_checks += 1
        self.last_collision_cause = None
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
            # In observed mode, station geometry comes from public depth only.
            if (contact_phase or self._observed is not None) and not (
                (robot1 and robot2) or (holding and carries and (robot1 or robot2))
            ):
                continue
            if robot1 and robot2:
                if float(contact.dist) >= SELF_CLEARANCE_M:
                    continue
                self.last_collision_cause = f"self:{self.model.geom(geom1).name}:{self.model.geom(geom2).name}"
                return True
            if robot1 or robot2:
                if part1 or part2:
                    if holding:
                        if (geom2 if part1 else geom1) in self._pad_geoms:
                            continue
                        # Only the V pads may bear against the casting.
                        self.last_collision_cause = f"nonpad:{self.model.geom(geom1).name}:{self.model.geom(geom2).name}"
                        return True
                    if float(contact.dist) <= self.clearance_m:
                        self.last_collision_cause = f"robot_part:{self.model.geom(geom1).name}:{self.model.geom(geom2).name}"
                        return True
                    continue
                if float(contact.dist) > limit:
                    continue
                self.last_collision_cause = f"env:{self.model.geom(geom1).name}:{self.model.geom(geom2).name}"
                return True
            if carries:
                if float(contact.dist) > self.clearance_m:
                    continue
                self.last_collision_cause = f"part_env:{self.model.geom(geom1).name}:{self.model.geom(geom2).name}"
                return True  # carrying: the casting must not touch the environment
        if contact_phase:
            return False
        if self._observed is not None:
            geoms = np.concatenate((self._robot_geoms, self._part_geoms)) if holding else self._robot_geoms
            if self._under_desk_box is not None:
                lo, hi = self._under_desk_box
                rot = data.geom_xmat[geoms].reshape(-1, 3, 3)
                ctr = data.geom_xpos[geoms] + np.einsum("nij,nj->ni", rot, self.model.geom_aabb[geoms, :3])
                ext = np.einsum("nij,nj->ni", np.abs(rot), self.model.geom_aabb[geoms, 3:]) + self.clearance_m
                if np.any(np.all((ctr + ext >= lo) & (ctr - ext <= hi), axis=1)):
                    self.last_collision_cause = "under_desk"
                    return True
            if self._observed_hits(self._observed, self._robot_geoms, self.clearance_m):
                self.last_collision_cause = "obs_robot"
                return True
            if holding and self._observed_hits(self._observed, self._part_geoms, self.clearance_m):
                self.last_collision_cause = "obs_part"
                return True
            return False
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
        for seg, (a, b) in enumerate(zip(path[:-1], path[1:])):
            a = np.asarray(a, dtype=np.float64)
            b = np.asarray(b, dtype=np.float64)
            steps = max(1, int(np.ceil(float(np.max(np.abs(b - a))) / resolution)))
            for k in range(1, steps + 1):
                q = b if k == steps else a + (b - a) * (k / steps)
                if not self.valid(q) or self._checked_collision(q, base_qpos, holding, deadline):
                    cause = "invalid" if not self.valid(q) else (self.last_collision_cause or "collision")
                    raise ValueError(
                        f"densified frame collides / invalid at seg {seg}/{len(path) - 1} step {k}/{steps} ({cause})"
                    )
                out.append(q)
        return out

    def plan(self, q_start, q_goal, base_qpos, *, holding: bool = False,
             lock_lifter: bool = False,
             max_iters: int = 2200, step: float = 0.15, goal_bias: float = 0.15,
             shortcut_iters: int = 120, resolution: float = PATH_RESOLUTION_RAD,
             deadline: float | None = None) -> list[np.ndarray] | None:
        """Plan within a wall-clock budget, leaving the reason available on failure."""
        self._collision_checks = 0
        self.failure_reason = None
        self._rng = np.random.default_rng(self._seed)
        if deadline is None:
            deadline = time.monotonic() + PLANNING_TIMEOUT_S
        try:
            return self._plan(q_start, q_goal, base_qpos, holding, lock_lifter,
                              max_iters, step, goal_bias, shortcut_iters, resolution, deadline)
        except PlanningDeadlineExceeded:
            self.failure_reason = "planning_timeout"
            return None

    def _plan(self, q_start, q_goal, base_qpos, holding, lock_lifter,
              max_iters, step, goal_bias, shortcut_iters, resolution, deadline):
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
        if self._segment_free(q_start, q_goal, base_qpos, holding, resolution=resolution, deadline=deadline):
            return [q_start, q_goal]

        def trace(nodes, parents, idx):
            out = []
            while idx >= 0:
                out.append(nodes[idx])
                idx = parents[idx]
            return out

        def nearest_idx(nodes, target):
            arr = np.asarray(nodes)
            return int(np.argmin(np.max(np.abs(arr - target), axis=1)))

        def step_towards(q_from, target):
            direction = target - q_from
            scale = float(np.max(np.abs(direction)))
            if scale < 1e-6:
                return None
            q_next = np.clip(q_from + direction * min(1.0, step / scale), self._lo, self._hi)
            if not self.valid(q_next):
                return None
            if not self._segment_free(q_from, q_next, base_qpos, holding, resolution=resolution, deadline=deadline):
                return None
            return q_next

        nodes_a, parents_a = [q_start], [-1]
        nodes_b, parents_b = [q_goal], [-1]
        swapped = False
        path = None
        for _ in range(max_iters):
            _check_deadline(deadline)
            if self._rng.random() < goal_bias:
                target = nodes_b[0]
            else:
                target = self._rng.uniform(self._lo, self._hi)
                if lock_lifter:
                    target[7:10] = q_start[7:10]
                else:
                    total = abs(float(target[7:10].sum()))
                    if total > TORSO_SUM_MAX_RAD:
                        target[7:10] *= TORSO_SUM_MAX_RAD / total
            idx_a = nearest_idx(nodes_a, target)
            q_new = step_towards(nodes_a[idx_a], target)
            if q_new is not None:
                nodes_a.append(q_new)
                parents_a.append(idx_a)
                idx_a_new = len(nodes_a) - 1
                idx_b = nearest_idx(nodes_b, q_new)
                # Greedy RRT-Connect from tree B toward q_new.
                connected = False
                for _ in range(16):
                    _check_deadline(deadline)
                    dist = float(np.max(np.abs(q_new - nodes_b[idx_b])))
                    if dist <= step * 2.0 and self._segment_free(
                        nodes_b[idx_b], q_new, base_qpos, holding, resolution=resolution, deadline=deadline
                    ):
                        connected = True
                        break
                    q_b = step_towards(nodes_b[idx_b], q_new)
                    if q_b is None:
                        break
                    nodes_b.append(q_b)
                    parents_b.append(idx_b)
                    idx_b = len(nodes_b) - 1
                    if float(np.max(np.abs(q_new - q_b))) < 1e-6:
                        connected = True
                        break
                if connected:
                    branch_a = trace(nodes_a, parents_a, idx_a_new)
                    branch_b = trace(nodes_b, parents_b, idx_b)
                    if not swapped:
                        branch_a.reverse()
                        path = branch_a + branch_b
                    else:
                        branch_b.reverse()
                        path = branch_b + branch_a
                    break
            nodes_a, parents_a, nodes_b, parents_b = nodes_b, parents_b, nodes_a, parents_a
            swapped = not swapped
        if path is None:
            self.failure_reason = "no_path"
            return None
        return self._shortcut(path, base_qpos, holding, shortcut_iters, resolution, deadline)

    def _shortcut(self, path, base_qpos, holding, iterations, resolution, deadline):
        if len(path) <= 2:
            return path
        path = list(path)
        for _ in range(iterations):
            _check_deadline(deadline)
            i = int(self._rng.integers(0, len(path) - 2))
            j = int(self._rng.integers(i + 1, len(path)))
            if j - i <= 1:
                continue
            if self._segment_free(path[i], path[j], base_qpos, holding, resolution=resolution, deadline=deadline):
                path = path[: i + 1] + path[j:]
        return path

    @property
    def collision_checks(self) -> int:
        return self._collision_checks
