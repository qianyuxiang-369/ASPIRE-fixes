"""Sensor and reset conditions for host-only G1-swap evaluation."""

import math

import mujoco as mj
import numpy as np
from pyrobot_backend.web import OPERATIONS_KEY

from .swap_sim import SwapSimulation

NAMES = ("red", "black")
GOAL_TOLERANCE_M = 0.01

VISION = ("full", "head_rgb", "wrist", "mono", "noise")
# Changes relative to the development scene: red X/Y in mm, arm joint 2 in degrees.
BLIND = {"arm": (0, 0, 2), "object": (-14, 12, 0), "mixed": (12, -11, -2)}


def condition(seed):
    """Frozen v1 distribution. All lengths are metres and angles are radians."""
    rng = np.random.Generator(np.random.PCG64(seed))

    def xy(radius):
        return rng.uniform(-radius, radius, 2).tolist() if seed else [0.0, 0.0]

    return dict(
        version=1,
        seed=seed,
        cabinet_xy=xy(0.01),
        red_xy=xy(0.015),
        black_xy=xy(0.015),
        arm_rad=math.radians(rng.uniform(-2, 2)) if seed else 0.0,
        mass_scale=rng.uniform(0.9, 1.1) if seed else 1.0,
        friction_scale=rng.uniform(0.9, 1.1) if seed else 1.0,
    )


class Scene(SwapSimulation):
    def __init__(self, variant="full", *, seed=None, layout_yaw_deg=0.0):
        super().__init__()
        self.variant = variant
        self.rng = np.random.default_rng(3917 if seed is None else seed)
        self.condition = condition(seed or 0)
        if variant in BLIND:
            dx, dy, angle = BLIND[variant]
            self.condition.update(red_xy=[dx / 1000, dy / 1000], arm_rad=math.radians(angle))
        if layout_yaw_deg:
            self._rotate_layout(layout_yaw_deg)
        if seed or variant in BLIND or layout_yaw_deg:
            self._reset(self.condition)

    def _rotate_layout(self, degrees):
        """Rotate the initial centers about their centroid. Keep the task frame fixed."""
        theta = math.radians(degrees)
        if not math.isfinite(theta):
            raise ValueError("Layout angle must be finite")
        x, y = math.cos(theta), math.sin(theta)
        base = np.array([self.model.body(name).pos[:2] for name in NAMES])
        points = base + [self.condition[name + "_xy"] for name in NAMES]
        center = points.mean(axis=0)
        moved = center + (points - center) @ np.array([[x, y], [-y, x]])
        self.condition["layout_yaw_deg"] = degrees
        for name, delta in zip(NAMES, moved - base, strict=True):
            self.condition[name + "_xy"] = delta.tolist()

    def _reset(self, c):
        m, d = self.model, self.data
        m.body("cabinet").pos[:2] += c["cabinet_xy"]
        self.red_origin[:2] += c["cabinet_xy"]
        for name in NAMES:
            body = m.body(name)
            body.pos[:2] += c["cabinet_xy"]
            body.pos[:2] += c[name + "_xy"]
            body.mass[:] *= c["mass_scale"]
            body.inertia[:] *= c["mass_scale"]
            i = m.jnt_qposadr[body.jntadr[0]]
            m.qpos0[i : i + 3] = body.pos
            m.geom(name + "_contact").friction[0] *= c["friction_scale"]
        # MuJoCo mixes sliding friction by maximum. Scale the hand as well as the cans.
        m.geom_friction[m.geom_contype == 2, 0] *= c["friction_scale"]
        mj.mj_setConst(m, d)
        mj.mj_resetData(m, d)
        mj.mj_step(m, d, round(0.6 / m.opt.timestep))
        d.joint("left_arm_joint2").qpos[0] += c["arm_rad"]
        mj.mj_forward(m, d)
        for name in NAMES:
            if math.dist(d.body(name).xpos, m.body(name).pos) > 0.0002:
                raise ValueError("Unsettled initial condition")

    def configure(self, app):
        cameras = app[OPERATIONS_KEY].profile["sdk"]["cameras"]
        if self.variant == "wrist":
            del cameras["head"]
        for name, spec in cameras.items():
            if self.no_depth(name):
                spec.update(depth=False, aligned_depth=False)

    def no_depth(self, name):
        return self.variant == "mono" or (self.variant == "head_rgb" and name == "head")

    async def capture_observation(self, camera):
        frame = await super().capture_observation(camera)
        if self.no_depth(camera):
            frame["depth"] = None
        elif self.variant == "noise":
            depth = frame["depth"]
            depth += self.rng.normal(0, 0.005, depth.shape).astype(depth.dtype)
            depth[depth <= 0] = np.nan
        return frame


def localization(robot, events):
    result = events[-1]["result"] if events else None
    errors = dict.fromkeys(NAMES)
    for name in NAMES:
        point = result.get(name) if isinstance(result, dict) else None
        if (
            isinstance(point, list)
            and len(point) == 3
            and all(type(x) in (float, int) and math.isfinite(x) for x in point)
        ):
            truth = robot.data.body(name).xpos - robot.data.body("base_link").xpos
            errors[name] = math.dist(point, truth)
    captured = any(
        c["tool"] == "pyrobot.capture" and c["ok"] for e in events for c in (e["calls"] or [])
    )
    return dict(
        task="locate",
        errors_m=errors,
        captured=captured,
        success=captured and all(x is not None and x <= GOAL_TOLERANCE_M for x in errors.values()),
    )
