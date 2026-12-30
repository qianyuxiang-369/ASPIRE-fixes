"""Public G1 kinematic chain and active planning bounds for local solvers."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

# Intersect with the URDF. The Backend also permits a measured parked J4 near
# zero, but the disconnected parked position is not an active planning interval.
J4 = {"left": (-1.65, -0.05), "right": (0.05, 1.65)}


def measured_joints(arm, states, head_pose):
    """Fit the unreported waist and head from two SDK TCPs and optical pose.

    The three observations must be of the same stationary body posture. Check
    all three transforms, including the redundant constraints, before planning.
    """
    import mujoco as mj
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    model = arm.service.model
    head = json.loads((Path(model.urdf_path).parent / "camera_calibration.json").read_text())[
        "head"
    ]
    m, d = arm.m, arm.d

    def target(name, pose):
        return (
            m.body(name).id,
            np.array([pose[c] for c in "xyz"]),
            Rotation.from_quat([pose["q" + c] for c in "xyzw"]).as_matrix(),
        )

    body, pos, rot = target(head["mount"], head_pose)
    rot = rot @ np.array(head["rotation_matrix"]).T
    targets = [(body, pos - rot @ head["translation_vector"], rot)]
    measured = {}
    for side, names in model.arm_joints.items():
        s = states[side]
        measured.update(zip(names, s["joint_positions"], strict=True))
        targets.append(target(model.tcp_links[side], s["ee_pose"]))
    for name, value in measured.items():
        d.joint(name).qpos[0] = value
    rest = [i for i in range(m.njnt) if m.joint(i).name not in measured]

    def residual(q):
        d.qpos[rest] = q
        mj.mj_kinematics(m, d)
        return np.concatenate(
            [
                np.r_[
                    d.xpos[b] - p,
                    0.25 * Rotation.from_matrix(d.xmat[b].reshape(3, 3) @ r.T).as_rotvec(),
                ]
                for b, p, r in targets
            ]
        )

    fit = least_squares(residual, np.zeros(len(rest)), bounds=m.jnt_range[rest].T, method="dogbox")
    err = residual(fit.x).reshape(-1, 6)
    if (
        np.linalg.norm(err[:, :3], axis=1).max() > 0.0005
        or np.linalg.norm(err[:, 3:], axis=1).max() > 0.00025
    ):
        raise ValueError("Inconsistent TCPs or head camera pose; remeasure the stationary robot")
    if np.any((d.qpos < m.jnt_range[:, 0] - 1e-9) | (d.qpos > m.jnt_range[:, 1] + 1e-9)):
        raise ValueError("Measured joints outside URDF limits")
    return {m.joint(i).name: float(v) for i, v in enumerate(d.qpos)}


def _mounts(root, links):
    """Exclude direct mechanical joints and rigid mounting interfaces only."""
    parent = {j.find("child").get("link"): j.find("parent").get("link") for j in root.iter("joint")}
    ignore = {}
    for name in links:
        if parent.get(name) in links:
            ignore[name] = [parent[name]]
    # Both shoulder mounts are rigidly attached through link-arm (no mesh).
    # Link1 and the pitch body share the shoulder bearing in the original CAD.
    for side in ("l", "r"):
        ignore[f"base_link_{side}"] = ["link-pitch_body"]
        ignore[f"Link1_{side}"].append("link-pitch_body")
    return ignore


def robot_config(
    backend, directory, spheres, *, left_hand=None, active=None, positions=None, payload_slots=0
):
    """Build cuRobo v2 input in a caller-owned scratch directory.

    Full model by default. Single-arm planning locks every other joint to an
    explicit measurement. A reduced tool replaces only the specified TCP geometry.
    """
    folder = Path(backend) / "configs/robots/agibot_g1"
    profile = json.loads((folder / "profile.json").read_text())
    root = ET.parse(folder / "model.urdf").getroot()
    arms = {s: profile["motors"]["groups"][s]["joints"] for s in J4}
    for side, (lo, hi) in J4.items():
        limit = root.find(f"joint[@name='{arms[side][3]}']/limit")
        limit.set("lower", str(max(lo, float(limit.get("lower")))))
        limit.set("upper", str(min(hi, float(limit.get("upper")))))
    joints = {
        j.get("name"): j.find("limit") for j in root.iter("joint") if j.get("type") != "fixed"
    }
    lock = {}
    if active is not None:
        for name, bound in joints.items():
            if name in arms[active]:
                continue
            if positions is None or name not in positions:
                raise ValueError(f"Missing stationary joint {name}")
            value = float(positions[name])
            if not float(bound.get("lower")) <= value <= float(bound.get("upper")):
                raise ValueError(f"Stationary joint outside active range: {name}")
            lock[name] = value

    geometry = dict(spheres)
    if left_hand is not None:
        geometry[profile["ee_links"]["left"]] = left_hand
    if set(geometry) != {
        link.get("name") for link in root.iter("link") if link.find("collision") is not None
    }:
        raise ValueError("G1 collision geometry does not match the URDF")
    for mesh in root.iter("mesh"):
        path = mesh.get("filename").removeprefix("package://")
        mesh.set("filename", str(Path(backend).resolve() / "assets/agibot-g1/robots" / path))
    if payload_slots:
        # A separate link keeps payload-vs-wrist pairs. Only the tool it is
        # attached to can touch it. Empty slots use cuRobo's inactive radius.
        ET.SubElement(root, "link", name="payload")
        joint = ET.SubElement(root, "joint", type="fixed", name="attachment")
        ET.SubElement(joint, "parent", link=profile["ee_links"][active])
        ET.SubElement(joint, "child", link="payload")
        geometry["payload"] = np.tile([0, 0, 0, -1.0], (payload_slots, 1))
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    urdf = directory / "active.urdf"
    ET.ElementTree(root).write(urdf, encoding="utf-8")
    tips = profile["ee_links"]
    return dict(
        kinematics=dict(
            base_link="base_link",
            urdf_path=str(urdf),
            asset_root_path=str(directory),
            format_version=2.0,
            tool_frames=[tips[active]] if active else list(tips.values()),
            lock_joints=lock or None,
            collision_link_names=list(geometry),
            collision_spheres={
                name: [dict(center=p[:3].tolist(), radius=float(p[3])) for p in np.asarray(balls)]
                for name, balls in geometry.items()
            },
            self_collision_buffer=dict.fromkeys(geometry, 0.0),
            self_collision_ignore=_mounts(root, geometry),
        )
    )
