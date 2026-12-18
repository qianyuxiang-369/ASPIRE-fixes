"""Bounded alternative arm postures for fixed-base S2 transfers."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import LIFTER_COMMAND_LIMIT_RAD, TCP_SITE
from .transit_planner import JOINTS_10


class BranchIK:
    """Solve in scratch data from encoders. Never interpolate across IK branches."""

    # Joint seeds for elbow-out, wrist-over and wrist-under configurations.
    # They are numerical initial guesses only, never commanded waypoints.
    POSTURES = (
        (1.3, -0.3, 0, -1.6, 1.8, -1.3, -0.3, 0.7, -0.4, -0.7),
        (1.74, -0.27, 0.09, -1.88, -2.61, -0.38, -0.37, 0, 0, 0),
        (1.0, -0.7, 0, -1.1, 1.6, 1.1, -1.0, 0, -0.2, -0.2),
        # Keep a neutral reference after retreat, when the current wrist is
        # far from the original preflight posture.
        (0.06, -1.85, -1.27, -1.57, 1.51, 0.92, -0.62, 0, 0, 0),
    )

    def __init__(self, model, encoders):
        import mujoco

        self.mj = mujoco
        self.model = model
        self.data = mujoco.MjData(model)
        self.data.qpos[:] = encoders
        joints = [model.joint(name) for name in JOINTS_10]
        self.indices = [int(j.qposadr[0]) for j in joints]
        self.dofs = [int(j.dofadr[0]) for j in joints]
        limits = np.asarray([j.range for j in joints])
        self.lo, self.hi = limits[:, 0] + 0.012, limits[:, 1] - 0.012
        self.site = model.site(TCP_SITE).id
        self.jac = np.empty((6, model.nv))
        self.eye = 0.001 * np.eye(6)

    def solve(self, target, seed):
        q = np.clip(seed, self.lo, self.hi)
        cap = LIFTER_COMMAND_LIMIT_RAD - 0.005
        for _ in range(52):
            self.data.qpos[self.indices] = q
            self.mj.mj_kinematics(self.model, self.data)
            self.mj.mj_comPos(self.model, self.data)
            dp = target[:3, 3] - self.data.site_xpos[self.site]
            rotation = self.data.site_xmat[self.site].reshape(3, 3)
            da = Rotation.from_matrix(target[:3, :3] @ rotation.T).as_rotvec()
            pitch = q[7:].sum()
            if np.linalg.norm(dp) < 0.00015 and np.linalg.norm(da) < 0.001:
                if abs(pitch) <= LIFTER_COMMAND_LIMIT_RAD:
                    return q
                return None
            self.mj.mj_jacSite(self.model, self.data, self.jac[:3], self.jac[3:], self.site)
            jac = self.jac[:, self.dofs]
            error = np.concatenate([dp, da])
            # Remove saturated columns, then solve the free directions again.
            for _pass in range(5):
                step = jac.T @ np.linalg.solve(jac @ jac.T + self.eye, error)
                blocked = ((q <= self.lo + 1e-5) & (step < 0)) | (
                    (q >= self.hi - 1e-5) & (step > 0)
                )
                outward = abs(pitch) >= cap - 1e-6 and pitch * step[7:].sum() > 1e-6
                if not blocked.any() and not outward:
                    break
                jac[:, blocked] = 0
                if outward:
                    jac[:, 7:] -= jac[:, 7:].mean(axis=1, keepdims=True)
            peak = np.max(np.abs(step))
            if peak < 1e-6:
                break
            q = np.clip(q + min(1, 0.4 / peak) * step, self.lo, self.hi)
            pitch = q[7:].sum()
            q[7:] -= (pitch - np.clip(pitch, -cap, cap)) / 3
            q = np.clip(q, self.lo, self.hi)
        return None

    def solutions(self, target, start):
        for seed in (start, *self.POSTURES):
            result = self.solve(target, seed)
            if result is not None:
                yield result
