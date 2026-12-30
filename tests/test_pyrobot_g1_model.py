"""G1 planning description, no SDK session, service or GPU needed."""

import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPOS = Path(os.getenv("PYROBOT_REPOS", ROOT / ".venv-pyrobot/repos"))
BACKEND = REPOS / "pyrobotool_backend"
ASSETS = REPOS / "pyrobot-sdk/examples/G1-swap"
URDF = BACKEND / "configs/robots/agibot_g1/model.urdf"


@pytest.fixture
def model(monkeypatch):
    if not URDF.is_file() or not (ASSETS / "hand.py").is_file():
        pytest.skip("Local G1 assets not installed")
    monkeypatch.syspath_prepend(str(ROOT / "experiments/pyrobot"))
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import g1_model
    from pyrobot_swap import tool

    return g1_model, tool


def test_fingers_follow_measured_opening(model):
    _, tool = model
    opened, half, closed = [tool.hand_spheres(ASSETS, o) for o in (1, 0.5, 0)]
    assert len(opened) == len(half) == len(closed)
    assert np.all(opened[:, 3] > 0)
    np.testing.assert_array_equal(opened[:, 3], closed[:, 3])
    # Distal tips above the palm converge on closure. Base and palm do not move.
    tips = opened[:, 1] > 0.06
    assert tips.any()
    assert np.ptp(opened[tips, 2]) > np.ptp(half[tips, 2]) > np.ptp(closed[tips, 2])
    np.testing.assert_array_equal(opened[opened[:, 1] < 0.01], closed[opened[:, 1] < 0.01])
    with pytest.raises(ValueError):
        tool.hand_spheres(ASSETS, 1.1)


@pytest.mark.parametrize("side", ["left", "right"])
def test_measured_chain_and_mounts(tmp_path, model, side):
    g1, tool = model
    xml = ET.parse(URDF)
    spheres = {
        link.get("name"): [[0, 0, 0, 0.01]]
        for link in xml.iter("link")
        if link.find("collision") is not None
    }
    joints = {j.get("name"): 0.0 for j in xml.iter("joint") if j.get("type") != "fixed"}
    joints.update(
        left_arm_joint4=-0.9, right_arm_joint4=1.1, joint_lift_body=0.103, joint_head_pitch=0.3
    )
    hand = tool.hand_spheres(ASSETS, 0.35)
    cfg = g1.robot_config(
        BACKEND, tmp_path, spheres, left_hand=hand, active=side, positions=joints, payload_slots=32
    )["kinematics"]
    assert cfg["base_link"] == "base_link"
    assert cfg["tool_frames"] == ["Link_hand_" + side[0]]
    assert cfg["self_collision_ignore"]["payload"] == cfg["tool_frames"]
    assert len(cfg["collision_spheres"]["payload"]) == 32
    assert all(b["radius"] < 0 for b in cfg["collision_spheres"]["payload"])
    assert cfg["lock_joints"] == {
        k: v for k, v in joints.items() if not k.startswith(side + "_arm")
    }
    built = ET.parse(cfg["urdf_path"])
    for j in xml.iter("joint"):
        if j.get("type") == "fixed":
            continue
        name = j.get("name")

        def limits(joint):
            limit = joint.find("limit")
            return float(limit.get("lower")), float(limit.get("upper"))

        lo, hi = limits(j)
        new = limits(built.find(f"joint[@name='{name}']"))
        assert lo <= new[0] < new[1] <= hi
        if name.endswith("joint4"):
            assert new == ((lo, -0.05) if name.startswith("left") else (0.05, hi))
        else:
            assert new == (lo, hi)
    assert len(cfg["collision_spheres"]["Link_hand_l"]) == len(hand)
    assert len(cfg["collision_spheres"]["Link_hand_r"]) == 1
    ignored = {frozenset((a, b)) for a, ls in cfg["self_collision_ignore"].items() for b in ls}
    for a, b in [
        ("Link2_l", "link-pitch_body"),
        ("Link2_r", "base_link"),
        ("Link_hand_l", "Link_hand_r"),
        ("Link_hand_r", "link-pitch_head"),
        ("base_link", "link-pitch_body"),
    ]:
        assert frozenset((a, b)) not in ignored
    del joints["joint_head_yaw"]
    with pytest.raises(ValueError, match="joint_head_yaw"):
        g1.robot_config(BACKEND, tmp_path, spheres, active=side, positions=joints)
    with pytest.raises(ValueError, match="outside"):
        g1.robot_config(
            BACKEND, tmp_path, spheres, active=side, positions=dict(joints, joint_head_yaw=2.0)
        )
    with pytest.raises(ValueError, match="geometry"):
        g1.robot_config(BACKEND, tmp_path, {})


def test_thin_shell_fit_deterministic(monkeypatch):
    trimesh = pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(ROOT / "experiments/pyrobot"))
    import fit_g1

    mesh = trimesh.creation.box(extents=[0.024, 0.04, 0.05])
    mesh.update_faces(np.arange(len(mesh.faces) - 1))
    a = np.array(fit_g1._fit("link", mesh))
    np.testing.assert_array_equal(a, fit_g1._fit("link", mesh))
    assert np.all(a[:, 3] > 0)
    distance = np.linalg.norm(mesh.vertices[:, None, :] - a[None, :, :3], axis=-1) - a[:, 3]
    assert distance.min(axis=1).max() <= 0.0061


def test_payload_cover_and_release(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "experiments/pyrobot"))
    from trajectory import payload_spheres

    local = np.array([[0, -1, 0, 0.1], [1, 0, 0, -0.2], [0, 0, 1, 0.3], [0, 0, 0, 1]])
    size = [0.042, 0.1, 0.233]
    points = (np.indices([21] * 3).reshape(3, -1).T / 20 - 0.5) * size
    world = points @ local[:3, :3].T + local[:3, 3]
    payload = dict(size=size, tcp_from_box=local.tolist())
    fitted = payload_spheres(payload, 128)
    assert fitted.shape == (128, 4)
    d = np.linalg.norm(world[:, None, :] - fitted[None, :, :3], axis=-1) - fitted[:, 3]
    assert d.min(axis=1).max() < 1e-10
    assert np.all(payload_spheres(None, 128)[:, 3] < 0)


def test_chords_and_timing(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "experiments/pyrobot"))
    from trajectory import resample, sample_joints

    t = np.linspace(0, 1, 121)
    path = np.array([t, t**3, np.sin(t * 5)]).T
    chords, dt = resample(path, 0.025)
    assert len(chords) < len(path)
    np.testing.assert_equal(chords[[0, -1]], path[[0, -1]])
    assert len(dt) == len(chords) - 1 and min(dt) >= 0.2 and sum(dt) >= 3
    for j in range(path.shape[1]):
        assert np.max(abs(path[:, j] - np.interp(t, chords[:, 0], chords[:, j]))) <= 0.002
    samples = sample_joints(chords, 0.003)
    np.testing.assert_equal(samples[[0, -1]], path[[0, -1]])
    assert abs(np.diff(samples, axis=0)).max() <= 0.003 + 1e-12
