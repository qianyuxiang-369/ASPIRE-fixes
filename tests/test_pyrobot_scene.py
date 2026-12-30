"""Observation-only geometry and reversible planning snapshots."""

import numpy as np
import pytest

sdk = pytest.importorskip("pyrobot_sdk")
pytest.importorskip("requests")  # ASPIRE HTTP providers run in the policy environment.

from cap_harness.contracts import PointCloud  # noqa: E402
from cap_harness.pyrobot import scene  # noqa: E402


def frame(depth):
    return sdk.Observation(
        np.zeros((2, 2, 3), np.uint8),
        np.array([[depth, np.nan], [0.0, 1.0]]),
        sdk.Pose6D(2, 0, 0, 0, 0, 0, 1),
        sdk.CameraIntrinsics(1, 1, 0, 0, 2, 2),
        "head",
        45.0,
    )


def test_occlusion_and_multiview():
    sample = [[2, 0, 1], [2, 0, 0.5], [2, 0, 1.1], [2, 0, -1], [3, 0, 1], [2, 2, 1]]
    a, b = frame(1.0), frame(1.1)
    assert scene.depth_visibility([a], sample) == [
        "surface",
        "free",
        "unknown",
        "unknown",
        "unknown",
        "unknown",
    ]
    assert scene.depth_visibility([a, b], sample)[:3] == ["conflict", "free", "surface"]
    fused = scene.fuse_clouds([a, b, a])
    assert fused.points.tolist() == [[2, 0, 1], [3, 1, 1], [2, 0, 1.1]]
    assert np.isnan(a.depth[0, 1]) and fused.colors.shape == (3, 3)
    with pytest.raises(ValueError, match="base_link"):
        scene.fuse_clouds([PointCloud([[1, 2, 3]], "optical")])


def test_unknown_faces_and_size_bounds():
    points = PointCloud([[2, 0, 1], [3, 1, 2]], "base_link")
    assert len(scene.obstacle(points).uncertain) == 6
    b = scene.obstacle(points, bottom=0.5, max_size=[2, 1, 2])
    assert b.bounds == [1, 0, 0.5, 4, 1, 2.5] and not b.uncertain
    with pytest.raises(ValueError, match="enclose"):
        scene.obstacle(points, max_size=[1, 1, 0.5])
    s = scene.Surface(
        None, np.array([2.0, 0, 2]), np.array([3.0, 1, 2]), ["xmin"], ["xmin", "ymax"]
    )
    assert scene.obstacle(s, bottom=1).uncertain == s.uncertain
    assert scene.obstacle(s, bottom=1, max_size=[2, 3, 1]).bounds == [1, 0, 1, 3, 3, 2]
    assert s.minimum[2] == 2
    with pytest.raises(ValueError, match="surface bottom"):
        scene.obstacle(s)
    with pytest.raises(ValueError):
        scene.obstacle(points, padding=-0.02)


def test_attachment_and_release_preserve_other_obstacles():
    a = scene.obstacle([0, 1, 1, 2, 3, 3])
    b = scene.obstacle([4, 0, 0, 5, 1, 1])
    source = scene.collision_scene({"work": a, "barrier": b})
    tcp = sdk.Pose6D(0, 0, 1, 0, 0, 1, 0)
    held = scene.attach_object(source, "work", "right", tcp)
    assert set(source.objects) == {"work", "barrier"} and source.payload is None
    assert held.objects == {"barrier": b}
    assert np.array(held.payload.tcp_from_box)[:3, 3].tolist() == [-1, -2, 1]
    with pytest.raises(ValueError):
        scene.attach_object(held, "barrier", "right", tcp)
    moved = scene.collision_scene({"barrier": a}, previous=held)
    assert moved.payload == held.payload
    end = scene.collision_scene({"work": b}, previous=moved)
    assert end.payload is None and end.objects == {"work": b, "barrier": a}


def test_shared_world_forwarding(monkeypatch):
    capture = frame(1)
    dual = [sdk.ArmState(capture.camera_pose, [v] * 7, None, 1.0, 1.0) for v in [0.0, 0.1]]
    box = scene.obstacle([1, 1, 1, 2, 2, 2])
    world = scene.collision_scene({"o": box})
    path = [[1, 2, 3, 0, 0, 0, 1]]
    calls = []

    def plan(*args, **kwargs):
        calls.append((args, kwargs))
        return scene.PathPlan(False, None, [], [], [], {})

    monkeypatch.setattr(scene, "_plan", plan)
    for planner in (scene.plan_scene, scene.plan_motion):
        with pytest.raises(ValueError, match="get_state"):
            planner(sdk.Result(True, dual), capture, path, "right", world)
        with pytest.raises(ValueError, match="capture"):
            planner(dual, sdk.Result(True, capture), path, "right", world)
        planner(dual, capture, path, "right", world, segment_boxes={0: [box.bounds]})
    for args, opts in calls:
        assert args[0] is dual[1] and args[3:5] == ([box.bounds], {0: [box.bounds]})
        assert opts["world"]["passive"] == "left" and opts["world"]["other"]["opening_ratio"] == 1
    assert calls[0][1]["world"] == calls[1][1]["world"] and calls[1][1]["curobo"]
    for invalid in [[], [[path, path]], path * 9]:
        with pytest.raises(ValueError, match="TCP targets"):
            scene.plan_motion(dual, capture, invalid, "left", world)
    assert len(calls) == 2


def test_replan_keeps_selected_sdk_pose_per_leg(monkeypatch):
    from cap_harness.pyrobot import planning

    capture = frame(1)
    state = sdk.ArmState(capture.camera_pose, [0.0] * 7, None, 1.0, 1.0)
    dual = [state, state]
    scene_data = scene.collision_scene({})
    targets = np.array([[[a, b, 0, 0, 0, 0, 1] for b in (1, 2)] for a in (3, 4)])
    calls = []

    def compute(request):
        calls.append(request)
        indices = [1, 0] if len(calls) == 1 else [0, 0]
        return dict(
            candidate=indices[0], waypoints=[], segments=[], diagnostics=dict(indices=indices)
        )

    monkeypatch.setattr(planning, "_compute", compute)
    plan = scene.plan_scene(dual, capture, targets, "left", scene_data, swivel=True)
    for fn in (scene.plan_scene, scene.plan_motion):
        again = fn(dual, capture, plan.poses, "left", scene_data)
        assert again.poses == plan.poses
        assert calls[-1]["paths"] == [targets[[1, 0], [0, 1]].tolist()]
    assert calls[-1]["curobo"] and not calls[-1]["swivel"]
