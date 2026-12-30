"""Geometry and resampling shared by the local planner and independent checks."""

import numpy as np


def payload_spheres(payload, capacity):
    """Enclose an oriented box by circumscribing cells, expressed in the TCP."""
    balls = np.tile([0, 0, 0, -1.0], (capacity, 1))
    if payload is None:
        return balls
    size = np.asarray(payload["size"])
    transform = np.asarray(payload["tcp_from_box"])
    counts = np.ones(3, dtype=int)
    while True:
        step = size / counts
        axis = step.argmax()
        if counts.prod() * (counts[axis] + 1) > capacity * counts[axis]:
            break
        counts[axis] += 1
    centers = (np.indices(counts).reshape(3, -1).T + 0.5) * step - size / 2
    balls[: len(centers), :3] = centers @ transform[:3, :3].T + transform[:3, 3]
    balls[: len(centers), 3] = np.linalg.norm(step) / 2
    return balls


def resample(q, dt, tolerance=0.002):
    """Preserve joint-path shape during SDK retiming. Recheck the output for collisions."""
    # Keep the largest interpolation error until each chord fits at every
    # original sample. Never round individual joints or discard the endpoint.
    keep = [0]
    spans = [(0, len(q) - 1)]
    while spans:
        i, j = spans.pop()
        errors = abs(q[i : j + 1] - np.linspace(q[i], q[j], j - i + 1)).max(axis=1)
        k = i + errors.argmax()
        if errors[k - i] > tolerance:
            spans.extend([(k, j), (i, k)])
        else:
            keep.append(j)
    return q[keep], np.maximum(np.diff(keep) * dt, 0.2)


def sample_joints(points, step):
    """Piecewise joint-linear interpolation, including all endpoints."""
    samples = [points[:1]]
    for start, end in zip(points, points[1:]):
        count = max(1, int(np.ceil(abs(end - start).max() / step)))
        samples.append(np.linspace(start, end, count + 1)[1:])
    return np.vstack(samples)
