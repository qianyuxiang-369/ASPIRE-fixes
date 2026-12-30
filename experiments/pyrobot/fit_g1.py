"""Offline collision model preparation for the disconnected, thin G1 meshes."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
import trimesh


def _cap(name, mesh, xyz, radius):
    # Preserve the small air gap between the upright and the tilting body.
    # Their facing planes are +X in base_link and +Y in link-pitch_body.
    if name == "base_link":
        deck = 0.001
        front = mesh.vertices[mesh.vertices[:, 2] > deck, 0].max()
        distance = np.maximum(front - xyz[..., 0], deck - xyz[..., 2])
    elif name == "link-pitch_body":
        distance = mesh.bounds[1, 1] - xyz[..., 1]
    else:
        return radius
    return np.minimum(radius, distance + 0.002)


def _fit(name, mesh):
    """Fit a sparse cover, retaining small features missed by the volume approximation."""
    rng = np.random.default_rng(0)
    size = mesh.extents.max()
    pitch = max(size / 200, 0.0009)
    points, _ = trimesh.sample.sample_surface(mesh, int(10 * mesh.area / pitch**2), seed=0)
    cells = np.rint((points - mesh.bounds[0]) / pitch).astype(int) + 2
    shell = np.zeros(cells.max(0) + 3, dtype=bool)
    shell[tuple(cells.T)] = True
    # A cell bracketed by surfaces on two axes is a candidate interior cell.
    sweep = np.maximum.accumulate
    votes = sum(sweep(shell, i) & np.flip(sweep(np.flip(shell, i), i), i) for i in range(3))
    solid = ndimage.binary_fill_holes(ndimage.binary_closing(shell | (votes >= 2)))
    d = ndimage.distance_transform_edt(solid)
    ridge = np.argwhere((d > 2) & (ndimage.maximum_filter(d, size=3) - d < 1.1))
    rng.shuffle(ridge)
    ridge = ridge[:16000]
    xyz = (ridge - 2) * pitch + mesh.bounds[0]
    tol = 0.006 if name == "link-pitch_body" else np.clip(np.sqrt(size) * 0.012, 0.004, 0.014)
    radius = _cap(name, mesh, xyz, (d[tuple(ridge.T)] - 1) * pitch + tol)
    xyz, radius = xyz[radius > pitch], radius[radius > pitch]
    surface = points[rng.choice(len(points), min(18000, len(points)), replace=False)]
    near = cKDTree(surface).query_ball_point(xyz, radius + min(0.004, tol * 0.3))
    # Greedy set cover. Update only candidates touching newly covered points.
    count = np.array(list(map(len, near)), dtype=np.int32)
    ptr = np.cumsum(np.r_[0, count])
    indices = np.concatenate(near).astype(np.int32)
    cover = csr_matrix(
        (np.ones(len(indices), np.int32), indices, ptr), shape=(len(xyz), len(surface))
    )
    reverse = cover.T.tocsr()
    left = np.ones(len(surface), bool)
    balls = []
    while left.mean() > 0.04 and count.max():
        i = count.argmax()
        balls.append([*xyz[i], radius[i]])
        new = indices[ptr[i] : ptr[i + 1]]
        new = new[left[new]]
        left[new] = False
        count -= np.bincount(reverse[new].indices, minlength=len(count)).astype(np.int32)

    # Fill local gaps without increasing every sphere or bridging chassis components.
    gap = np.clip(0.013 * size, 0.006, 0.015)
    probes = np.vstack([mesh.vertices, surface])
    a = np.asarray(balls)
    error = np.concatenate(
        [(cdist(p, a[:, :3]) - a[:, 3]).min(1) for p in np.array_split(probes, 32)]
    )
    while error.max() > gap:
        x = probes[error.argmax()]
        r = _cap(name, mesh, x, gap * 0.72)
        balls.append([*x, r])
        error = np.minimum(error, np.linalg.norm(probes - x, axis=1) - r)
    return np.round(balls, 7).tolist()


def fit_robot(backend):
    model = ET.parse(backend / "configs/robots/agibot_g1/model.urdf")
    shapes = {}
    for link in model.iter("link"):
        for part in link.findall("collision"):
            path = part.find("geometry/mesh").get("filename").removeprefix("package://")
            mesh = trimesh.load_mesh(backend / "assets/agibot-g1/robots" / path)
            pose = part.find("origin")
            if pose is not None:
                transform = np.eye(4)
                transform[:3, 3] = np.fromstring(pose.get("xyz", "0 0 0"), sep=" ")
                angles = np.fromstring(pose.get("rpy", "0 0 0"), sep=" ")
                transform[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()
                mesh.apply_transform(transform)
            name = link.get("name")
            shapes.setdefault(name, []).extend(_fit(name, mesh))
    return shapes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fitted = fit_robot(args.backend)
    args.output.write_text(json.dumps(fitted, sort_keys=True, separators=(",", ":")) + "\n")
    print(f"{len(fitted)} links, {sum(map(len, fitted.values()))} spheres")
