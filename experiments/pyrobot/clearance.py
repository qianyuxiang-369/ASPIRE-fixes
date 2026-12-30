"""Sampled obstacle checks on robot geometry only, independent of the simulator."""

import json
import runpy
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def _base_boxes(assets, base):
    """Keep the space between disconnected parts of the fixed G1 chassis."""
    m = mj.MjModel.from_xml_path(str(assets / "robot.xml"))
    geom = m.geom(m.body(base.get("name")).geomadr[0])
    mesh = m.mesh(geom.dataid[0])
    start = mesh.faceadr[0]
    faces = m.mesh_face[start : start + mesh.facenum[0]]
    edges = (faces.ravel(), np.roll(faces, 1, axis=1).ravel())
    size = mesh.vertnum[0]
    graph = csr_matrix((np.ones(faces.size), edges), shape=(size, size))
    n, labels = connected_components(graph, directed=False)
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, geom.quat)
    start = mesh.vertadr[0]
    points = m.mesh_vert[start : start + size] @ rot.reshape(3, 3).T + geom.pos
    for i in range(n):
        part = points[labels == i]
        lo, hi = part.min(axis=0), part.max(axis=0)
        ET.SubElement(
            base,
            "geom",
            type="box",
            pos=" ".join(map(str, (lo + hi) / 2)),
            size=" ".join(map(str, np.maximum(1e-5, (hi - lo) / 2))),
            contype="0",
            conaffinity="2",
            group="0",
        )


def _geometry(assets, joints, side=None):
    # No scene.xml or object state. Reuse the public robot and tool geometry.
    tree = ET.parse(assets / "robot.xml").getroot()
    tree.find("compiler").set("meshdir", str(assets / "meshes"))
    runpy.run_path(str(assets / "hand.py"))["add_hand"](tree)
    world = tree.find("worldbody")
    moving, unknown = set(), set()
    for name in ("left", "right"):
        branch = world.find(f".//joint[@name='{joints[name][0]}']/..")
        (moving if side is None or name == side else unknown).update(branch.iter("geom"))
    # The one-piece hull overlaps the shoulders at rest. Keep its triangles
    # for visibility and use per-component bounds for collision checks.
    base = world.find("body")
    for g in world.iter("geom"):
        g.attrib.update(
            group="0" if g in unknown else "1",
            contype="2" if g in moving else "0",
            conaffinity="0" if g in base or g in unknown else "2",
        )
    _base_boxes(assets, base)
    return tree


def first_self_contact(assets, joints, model, states):
    """Post-run convex mesh screen on recorded joints, separate from task scoring."""
    tree = _geometry(assets, joints)
    m = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    d = mj.MjData(m)
    idx = [model.joint(m.joint(i).name).qposadr[0] for i in range(m.njnt)]
    with states.open() as stream:
        for i, line in enumerate(stream):
            sample = json.loads(line)
            if i == 0:
                origin = sample["sim"]
            d.qpos[:] = np.asarray(sample["qpos"])[idx]
            mj.mj_fwdPosition(m, d)
            if d.ncon:
                return dict(
                    sim_s=round(sample["sim"], 5),
                    video_s=round(sample["sim"] - origin, 5),
                    links=[m.body(m.geom_bodyid[g]).name for g in d.contact[0].geom],
                )
    return None


class Clearance:
    def __init__(
        self, assets, arm, boxes, segment_boxes=None, *, opening=None, payload=None, labels=()
    ):
        side = arm.side if arm.posture is None else None
        tree = _geometry(assets, arm.service.model.arm_joints, side)
        world = tree.find("worldbody")
        self.labels = labels
        self.payload = payload
        self.mask = 2
        if payload:
            if arm.posture is None or payload["arm"] != arm.side:
                raise ValueError("Held object needs the measured robot and matching arm")
            tip = arm.service.model.tcp_links[arm.side]
            hand = set(world.find(f".//body[@name='{tip}']").iter("geom"))
            # Only the grasping tool can touch the payload. As a separate
            # body it is still tested against the wrist and the rest of the robot.
            self.mask |= 4
            for geom in world.iter("geom"):
                if geom not in hand and int(geom.get("conaffinity")):
                    geom.set("conaffinity", str(self.mask))
            held = ET.SubElement(world, "body", name="carried")
            ET.SubElement(held, "freejoint", name="rigid_attachment")
            ET.SubElement(
                held,
                "geom",
                type="box",
                contype="4",
                conaffinity="0",
                group="2",
                size=" ".join(map(str, np.array(payload["size"]) / 2)),
            )
            self.local = np.array(payload["tcp_from_box"])
        self.segment = {}
        obstacles = list(boxes)
        for j, extra in (segment_boxes or {}).items():
            self.segment[int(j)] = slice(len(obstacles), len(obstacles) + len(extra))
            obstacles.extend(extra)
        self.common = len(boxes)
        for i, bounds in enumerate(obstacles):
            low, high = np.array(bounds).reshape(2, 3)
            if np.any(low >= high):
                raise ValueError("Each obstacle requires XYZ min below max")
            ET.SubElement(
                world,
                "geom",
                name=f"obstacle_{i}",
                type="box",
                pos=" ".join(map(str, (low + high) / 2)),
                size=" ".join(map(str, (high - low) / 2)),
                contype="0",
                conaffinity=str(self.mask),
                group="2",
                margin="0.003",
            )
        self.m = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
        self.d = mj.MjData(self.m)
        if arm.posture is not None:
            from pyrobot_swap.tool import CLOSED_ANGLE

            if opening is None or not 0 <= opening <= 1:
                raise ValueError("Need measured left hand opening in [0, 1]")
            for name, value in arm.posture.items():
                self.d.joint(name).qpos[0] = value
            for j in world.find(".//body[@name='Link_hand_l']").iter("joint"):
                self.d.joint(j.get("name")).qpos[0] = (1 - opening) * CLOSED_ANGLE
        if payload:
            self.tcp = self.d.body(tip)
            self.object_q = self.d.joint("rigid_attachment").qpos
        self.idx = [self.m.joint(n).qposadr[0] for n in arm.names]
        self.lo, self.hi = arm.lo, arm.hi
        self.obstacles = self.m.geom_conaffinity[: len(obstacles)]

    def select(self, j):
        """World geoms precede body geoms. Only this leg's extra boxes apply."""
        self.obstacles[self.common :] = 0
        if j in self.segment:
            self.obstacles[self.segment[j]] = self.mask

    def blocked(self, q):
        self.d.qpos[self.idx] = q
        if self.payload:
            mj.mj_kinematics(self.m, self.d)
            r = self.tcp.xmat.reshape(3, 3)
            self.object_q[:3] = self.tcp.xpos + r @ self.local[:3, 3]
            mj.mju_mat2Quat(self.object_q[3:], (r @ self.local[:3, :3]).ravel())
        mj.mj_fwdPosition(self.m, self.d)
        return bool(self.d.ncon)

    def _label(self, g):
        if g < len(self.labels):
            return self.labels[g]
        if self.m.geom_contype[g] == 4:
            return "held:" + self.payload["name"]
        return self.m.geom(g).name or self.m.body(self.m.geom_bodyid[g]).name

    def clear(self, a, b, *, step=0.012):
        # Endpoint-inclusive samples in the same joint segment as the SDK.
        steps = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
        for i, q in enumerate(np.linspace(a, b, steps + 1)):
            if self.blocked(q):
                box, link = sorted(self.d.contact[0].geom, key=lambda g: self.m.geom_contype[g])
                self.contact = dict(
                    obstacle=self._label(box),
                    link=self._label(link),
                    fraction=round(i / steps, 4),
                )
                return False
        return True

    def connect(self, start, end, *, detour=False):
        if self.clear(start, end):
            return [end]
        self.first_contact = self.contact
        if not detour or self.blocked(start) or self.blocked(end):
            return None
        # Bounded one-bend search, shortest options first. No invented task waypoints.
        rng = np.random.default_rng(0)
        via = np.clip(
            (start + end) / 2 + rng.normal(size=(96, len(start))) * rng.uniform(0.2, 1, (96, 1)),
            self.lo,
            self.hi,
        )
        length = np.linalg.norm(via - start, axis=1) + np.linalg.norm(via - end, axis=1)
        for v in via[np.argsort(length)]:
            if not self.blocked(v) and self.clear(start, v) and self.clear(v, end):
                return [v, end]
        return None


def look_at(arm, state, camera, points, normal, guard):
    """Sample wrist configurations for a set of measured interest points."""
    from scipy.spatial.transform import Rotation
    from scipy.stats import qmc

    q0, _ = arm.initialize(state)
    origin, r0 = arm.fk(q0)
    pose = camera["camera_pose"]
    k = camera["intrinsics"]
    p = r0.T @ (np.array([pose[c] for c in "xyz"]) - origin)
    r = r0.T @ Rotation.from_quat([pose["q" + c] for c in "xyzw"]).as_matrix()
    q = qmc.scale(qmc.Halton(len(q0), scramble=True, seed=0).random(16384), arm.lo, arm.hi)
    fk = np.empty((len(q), 3, 4))
    for t, x in zip(q, fk):
        pos, rot = arm.fk(t)
        x[:, :3] = rot
        x[:, 3] = pos
    eye = fk[:, :, 3] + fk[:, :, :3] @ p
    offset = np.asarray(points) - eye[:, None]
    ray = offset @ fk[:, :, :3] @ r
    z = ray[:, :, 2]
    uv = ray[:, :, :2] / np.maximum(z[:, :, None], 1e-6) * [k["fx"], k["fy"]] + [k["cx"], k["cy"]]
    edge = np.abs(uv / [k["width"], k["height"]] * 2 - 1).max(axis=(1, 2))
    good = (z.min(axis=1) > 0.12) & (edge < 0.92)
    score = edge + 0.07 * np.linalg.norm(q - q0, axis=1) + 0.12 * z.mean(axis=1)
    if normal is not None:
        normal = np.asarray(normal) / np.linalg.norm(normal)
        facing = -(offset.mean(axis=1) @ normal) / np.linalg.norm(offset.mean(axis=1), axis=1)
        good &= facing > 0
        score -= 0.6 * facing
    indices = np.flatnonzero(good)
    diagnostics = dict(framed=len(indices), occluded=0, blocked=0)
    group = np.array([0, 1, 1, 0, 0, 0], dtype=np.uint8)
    for i in indices[np.argsort(score[indices])][:128]:
        if guard.blocked(q[i]):
            diagnostics["blocked"] += 1
            continue
        if any(
            0 <= mj.mj_ray(guard.m, guard.d, eye[i], v, group, True, -1, None) < 1 - 1e-5
            for v in offset[i]
        ):
            diagnostics["occluded"] += 1
            continue
        segment = guard.connect(q0, q[i], detour=True)
        if segment:
            x = fk[i]
            diagnostics["projected_px"] = uv[i].tolist()
            return dict(
                candidate=int(i),
                pose=np.r_[x[:, 3], Rotation.from_matrix(x[:, :3]).as_quat()].tolist(),
                waypoints=[q[i].tolist()],
                segments=[[v.tolist() for v in segment]],
                diagnostics=diagnostics,
            )
        diagnostics["blocked"] += 1
    return dict(candidate=None, pose=None, waypoints=[], segments=[], diagnostics=diagnostics)
