"""Swept CAD clearance between the open hand and an estimated casting."""

from __future__ import annotations

import numpy as np


class GripperClearance:
    """Check rigid translation in the TCP frame, independent of station layout."""

    def __init__(self, model):
        import mujoco as mj

        self.mj = mj
        self.model = model
        self.data = d = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, d, model.key("installed").id)
        mj.mj_fwdPosition(model, d)
        tcp = d.site("pneumatic_grasp_tcp")
        self.tcp = np.eye(4)
        self.tcp[:3, :3] = tcp.xmat.reshape(3, 3)
        self.tcp[:3, 3] = tcp.xpos
        self.part = int(model.joint("workpiece_free").qposadr[0])
        solid = (model.geom_contype | model.geom_conaffinity) != 0
        self.disk = np.flatnonzero(solid & (model.geom_bodyid == model.body("workpiece").id))
        jaw_bodies = [model.body("pneumatic_jaw_" + side).id for side in ("negative", "positive")]
        jaw_bodies.append(int(model.site("pneumatic_grasp_tcp").bodyid[0]))
        jaw_bodies.append(int(model.geom("pgc_envelope_0").bodyid[0]))
        self.hand = np.flatnonzero(solid & np.isin(model.geom_bodyid, jaw_bodies))
        if not self.disk.size or not self.hand.size:
            raise ValueError("missing hand or casting CAD")
        self.radii = model.geom_rbound[self.hand, None] + model.geom_rbound[self.disk]
        # Spindle CAD parts in spindle_fit_face coordinates (independent of station layout).
        sp_site = d.site("spindle_fit_face")
        sp_face = np.eye(4)
        sp_face[:3, :3] = sp_site.xmat.reshape(3, 3)
        sp_face[:3, 3] = sp_site.xpos
        sp_inv = np.linalg.inv(sp_face)
        self.spindle_cad = []
        for gid in np.flatnonzero(solid):
            gname = model.geom(int(gid)).name or ""
            if gname.startswith("spindle_"):
                G = np.eye(4)
                G[:3, :3] = d.geom_xmat[gid].reshape(3, 3)
                G[:3, 3] = d.geom_xpos[gid]
                rel = sp_inv @ G
                self.spindle_cad.append((int(gid), rel[:3, 3].copy(), rel[:3, :3].copy()))

    def _distance(self, relative, limit):
        # Transform only the predicted part in a scratch model configuration.
        mj, m, d = self.mj, self.model, self.data
        world = self.tcp @ relative
        j = self.part
        d.qpos[j : j + 3] = world[:3, 3]
        mj.mju_mat2Quat(d.qpos[j + 3 : j + 7], world[:3, :3].ravel())
        mj.mj_kinematics(m, d)
        delta = d.geom_xpos[self.hand, None] - d.geom_xpos[self.disk]
        ii, jj = np.nonzero(np.einsum("ijk,ijk->ij", delta, delta) < (self.radii + limit) ** 2)
        for i, k in zip(ii, jj):
            dist = mj.mj_geomDistance(m, d, int(self.hand[i]), int(self.disk[k]), limit, None)
            limit = min(limit, dist)
            if limit < 0.001:
                break
        return limit

    def clear(self, candidate):
        start, end = (candidate.targets[k] for k in ("hover", "grasp"))
        if not np.allclose(start[:3, :3], end[:3, :3]):
            return False
        # For pure translation the minimum distance can decrease by no more
        # than distance travelled. Advance conservatively from the tighter end.
        travel = end[:3, :3].T @ (end[:3, 3] - start[:3, 3])
        length = float(np.linalg.norm(travel))
        relative = candidate.tcp_from_disk.copy()
        progress = 0.0
        for _ in range(160):
            gap = self._distance(relative, 0.008)
            if gap < 0.001:
                return False
            if progress + gap - 0.001 >= length:
                return True
            if gap < 0.00101:
                return False
            progress += gap - 0.001
            relative[:3, 3] = candidate.tcp_from_disk[:3, 3] + travel * (progress / length)
        return False

    def clear_spindle(self, candidate, spindle, margin: float = 0.008):
        """Sweep the gripper down to the rotary face past the observed spindle."""
        # CAD in spindle face coordinates. Never use the station's installed world pose.
        m, d = self.model, self.data
        fixtures = self.spindle_cad
        stages = ("pregrasp", "grasp") if candidate.branch in ("pick", "regrasp") else ("transfer", "seat")
        start, end = (candidate.targets[k] for k in stages)
        if not np.allclose(start[:3, :3], end[:3, :3]):
            return False
        local = self.tcp @ np.linalg.inv(end)
        face = local @ spindle
        travel = local[:3, :3] @ (end[:3, 3] - start[:3, 3])
        length = float(np.linalg.norm(travel))
        progress = 0.0
        for _ in range(80):
            gap = 0.05
            for j, center, rot in fixtures:
                d.geom_xmat[j] = (face[:3, :3] @ rot).ravel()
                d.geom_xpos[j] = (
                    face[:3, 3] + face[:3, :3] @ center + travel * (progress / max(length, 1e-9))
                )
                for i in self.hand:
                    gap = min(gap, self.mj.mj_geomDistance(m, d, int(i), j, gap, None))
                    if gap < margin + 1e-5:
                        return False
            progress += gap - margin
            if progress >= length:
                return True
        return False
