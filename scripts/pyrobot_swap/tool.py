"""Public articulated tool model. No scene assets or simulator state."""

from functools import lru_cache
import itertools
import json
from pathlib import Path
import runpy
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

HAND = json.loads(Path(__file__).with_name("hand.json").read_bytes())
CLOSED_ANGLE = 0.153  # Coupled finger travel in the SDK example's reduced model.


@lru_cache(maxsize=1)
def _parts(assets):
    # Only hand.py replaces one geometry on the URDF's fixed tool frame.
    root = ET.Element("mujoco")
    palm = ET.SubElement(root, "body", name=HAND["link"])
    ET.SubElement(palm, "geom")
    runpy.run_path(str(assets / "hand.py"))["add_hand"](root)
    parts = []
    for link in palm.iter("body"):
        balls = []
        for geom in link.findall("geom"):
            size = np.fromstring(geom.get("size"), sep=" ")
            center = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
            if geom.get("type") == "box":
                # Circumscribe cells one layer thick across the narrow dimension.
                counts = np.ceil(1.75 * size / size.min()).astype(int)
                counts[size.argmin()] = 1
                half = size / counts
                axes = [np.linspace(-a + h, a - h, n) for a, h, n in zip(size, half, counts)]
                radius = np.linalg.norm(half)
                balls.extend([*(center + p), radius] for p in itertools.product(*axes))
                continue
            if geom.get("type") == "capsule":
                a, b = np.fromstring(geom.get("fromto"), sep=" ").reshape(2, 3)
            elif geom.get("type") == "cylinder":
                a, b = center + np.array([[0, 0, -size[1]], [0, 0, size[1]]])
            else:
                raise ValueError("Unsupported reduced hand geometry")
            length = np.linalg.norm(b - a)
            steps = int(np.ceil(length / size[0]))
            radius = np.hypot(size[0], length / steps / 2)
            balls.extend([*p, radius] for p in np.linspace(a, b, steps + 1))
        joint = link.find("joint")
        axis = np.zeros(3) if joint is None else np.fromstring(joint.get("axis"), sep=" ")
        parts.append((np.fromstring(link.get("pos", "0 0 0"), sep=" "), axis, np.array(balls)))
    return parts


def hand_spheres(assets, opening):
    """Return palm and finger spheres in the left TCP at the requested SDK opening."""
    if not 0 <= opening <= 1:
        raise ValueError("opening must be in [0, 1]")
    result = []
    for origin, axis, balls in _parts(assets):
        rotation = Rotation.from_rotvec(axis * (1 - opening) * CLOSED_ANGLE)
        result.append(np.c_[rotation.apply(balls[:, :3]) + origin, balls[:, 3]])
    return np.vstack(result)
