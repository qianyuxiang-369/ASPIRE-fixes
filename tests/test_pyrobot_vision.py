"""Same-frame policy perception with the loopback SDK and an in-memory provider."""

from dataclasses import replace
import json

import numpy as np
import pytest

sdk = pytest.importorskip("pyrobot_sdk")
pytest.importorskip("mcp")
import test_pyrobot  # noqa: E402

from cap_harness.contracts import Segmentation, SegmentationSet  # noqa: E402
from cap_harness.errors import ApiError, ErrorCode  # noqa: E402
from cap_harness.pyrobot import vision  # noqa: E402

station = test_pyrobot.station
native = test_pyrobot.native
policy = test_pyrobot.policy


def sample(camera="head"):
    return sdk.Observation(
        np.zeros((3, 4, 3), dtype=np.uint8),
        np.array([[1, 1, np.nan, np.inf], [0, 1, -1, 1], [1, 1, 1, 8]], dtype=">f4"),
        sdk.Pose6D(1, 2, 3, 0, 0, 0.6, 0.8),
        sdk.CameraIntrinsics(2, 3, 1, 1, 4, 3),
        camera,
        176.25,
    )


def segment(image, *args):
    mask = np.ones(image.rgb.shape[:2], dtype=bool)
    return SegmentationSet(True, [Segmentation(mask, "object", 0.9, image.frame, image.frame)])


@pytest.mark.parametrize("camera", ["head", "left_wrist", "right_wrist"])
def test_projection_and_frame_identity(camera):
    obs = sample(camera)
    original = obs.depth.tobytes()
    view = vision.calibrated(obs)
    assert view.timestamp_s == obs.timestamp
    np.testing.assert_allclose(view.camera_pose.quaternion_wxyz, [0.8, 0, 0, 0.6])
    mask = segment(view).segmentations[0]
    cloud = vision.mask_to_point_cloud(obs, mask)
    assert len(cloud.points) == 8 and cloud.frame == "base_link"
    np.testing.assert_allclose(cloud.points[2], [1, 2, 4])
    np.testing.assert_allclose(cloud.points[3], [1.28, 2.96, 4])
    assert len(vision.mask_to_point_cloud(obs, mask, trim_depth=True).points) == 7
    assert obs.depth.tobytes() == original
    for other in (replace(obs, timestamp=177), replace(obs, camera="other")):
        with pytest.raises(ValueError, match="frame"):
            vision.mask_to_point_cloud(other, mask)
    with pytest.raises(ValueError, match="resolution"):
        vision.calibrated(replace(obs, intrinsics=replace(obs.intrinsics, width=5)))


@pytest.mark.parametrize("missing", ["camera_pose", "intrinsics", "depth"])
def test_rgb_only(monkeypatch, missing):
    obs = replace(sample(), **{missing: None})
    monkeypatch.setattr(vision.Sam3Provider, "segment_points", staticmethod(segment))
    result = vision.segment_points(obs, [[0, 0]])
    assert result.ok
    with pytest.raises(ValueError, match=missing):
        vision.mask_to_point_cloud(obs, result.segmentations[0])


def test_policy_opt_in_and_reuse(monkeypatch, native, station):
    def graph():
        return native.call("get_capability_graph").structuredContent["sdk_policy"]

    monkeypatch.delenv("ASPIRE_PYROBOT_VISION", raising=False)
    code = "obs=pyrobot.capture('head').data\nresult=segment_text(obs,'object')"
    assert "vision" not in graph()
    assert not policy(native, code)["calls"]
    monkeypatch.setenv("ASPIRE_PYROBOT_VISION", "1")
    assert set(graph()["vision"]["functions"]) == {
        "segment_text",
        "segment_points",
        "mask_to_point_cloud",
        "estimate_geometry",
        "measure_surface",
    }
    assert not policy(native, code.replace(",'object'", ""))["calls"]
    monkeypatch.setattr(vision.Sam3Provider, "segment_text", staticmethod(segment))
    ref = policy(native, "result=pyrobot.capture('head').data")["result"]["rgb"]["ref"]
    result = policy(
        native,
        f"""obs=load_observation('{ref}')
s=segment_text(obs, 'object')
cloud=mask_to_point_cloud(obs, s.segmentations[0])
result=[s,cloud.points]""",
    )
    assert result["ok"] and result["calls"] == []
    assert result["result"][0]["segmentations"][0]["mask"]["shape"] == [2, 2]
    assert result["result"][1]["shape"] == [2, 3]
    assert not station.commands


def test_surface_noise_does_not_hide_clipping_or_a_narrow_protrusion(monkeypatch):
    xy = np.indices((21, 21)).reshape(2, -1).T * 0.003
    points = np.column_stack([xy, np.where(np.arange(len(xy)) % 2, 0.003, -0.003)])
    points[-1, 2] = 0.0
    points[0, 0] = -0.004
    border = np.full(len(points), 12)
    monkeypatch.setattr(vision, "_slice", lambda *_: (points, border))

    def estimate():
        return vision.measure_surface([None], 0, tolerance=0.008)

    surface = estimate()
    assert not surface.uncertain and surface.minimum[0] == -0.004
    border[0] = 0
    assert estimate().clipped == ["xmin"]
    border[0] = 12
    points[:, 2] = 0
    assert estimate().uncertain == ["xmin"]


def test_visible_surface_two_views_and_an_unrelated_patch():
    def frame(shift, start, end):
        d = np.zeros((64, 96))
        d[8:54, start:end] = 1
        d[12:20, 83:90] = 1
        return sdk.Observation(
            np.zeros((*d.shape, 3), dtype=np.uint8),
            d,
            sdk.Pose6D(shift, 0, 0, 0, 0, 0, 1),
            sdk.CameraIntrinsics(500, 500, 0, 0, 96, 64),
            "cam",
            1.0,
        )

    first, other = frame(0, 0, 50), frame(-0.05, 10, 65)
    cropped = vision.measure_surface(first, 1)
    assert cropped.clipped == cropped.uncertain == ["xmin"]
    merged = vision.measure_surface([first, other], 1)
    assert not merged.uncertain
    np.testing.assert_allclose(merged.center, [0.034, 0.061, 1])
    with pytest.raises(ValueError, match="Too few"):
        vision.measure_surface(first, 2)


def test_view_requests_only_missing_edges(monkeypatch):
    from cap_harness.pyrobot import planning

    def request(state, arm, boxes, **params):
        assert params["points"] == [[1, 3, 0], [1, 5, 0], [3, 5, 0]]
        assert params["normal"] == [0.0, 0.0, 1.0]
        return dict(pose=None, candidate=None, waypoints=[], segments=[], diagnostics={})

    monkeypatch.setattr(planning, "_request", request)
    extent = vision.Surface(np.array([2, 4, 0]), [1, 3, 0], [3, 5, 0], [], ["xmin", "ymax"])
    assert not planning.plan_view(None, sample("right_wrist"), extent, "right").ok


def test_axial_sampling_is_coordinate_equivariant():
    from scipy.spatial.transform import Rotation

    from cap_harness.pyrobot.planning import axial_grasps

    centers = [[0.2, 0.3, -0.6], [0.2, -0.4, 0.1]]
    axis = np.asarray([0.2, 0.5, 0.8])
    offset = np.array([-0.1, 0.07, 0.17])
    paths = axial_grasps(centers, axis, offset, standoff=[0.12, 0.0], samples=9)
    assert paths.shape == (18, 2, 7)
    for i, path in enumerate(paths):
        rot = Rotation.from_quat(path[0, 3:]).as_matrix()
        np.testing.assert_allclose(rot[:, 0], (1 if i < 9 else -1) * axis / np.linalg.norm(axis))
        np.testing.assert_allclose(path[0, 3:], path[1, 3:])
        np.testing.assert_allclose(
            path[:, :3] + rot @ offset + np.outer([0.12, 0], rot[:, 1]), centers
        )
    with pytest.raises(ValueError):
        axial_grasps(centers, [0, 0, 0], offset)
    assert axial_grasps(centers[0], axis, offset, samples=180).shape == (360, 1, 7)
    with pytest.raises(ValueError, match="angular samples"):
        axial_grasps(centers, axis, offset, samples=181)
    with pytest.raises(ValueError, match="one distance per center"):
        axial_grasps(centers[0], axis, offset, standoff=[0.12, 0.0])


def test_planning_is_opt_in_and_passive(monkeypatch, native, station):
    def graph():
        return native.call("get_capability_graph").structuredContent["sdk_policy"]

    monkeypatch.delenv("ASPIRE_PYROBOT_PLANNING", raising=False)
    code = "p=axial_grasps([0,0,0],[1,0,0],[0,0,0],samples=3)\nresult=p.shape"
    assert "planning" not in graph()
    assert not policy(native, code)["ok"]
    monkeypatch.setenv("ASPIRE_PYROBOT_PLANNING", "1")
    assert graph()["planning"].keys() == {"axial_grasps", "plan_paths", "plan_view"}
    assert policy(native, code)["result"] == [6, 1, 7]
    assert not policy(native, "pyrobot.get_state('left')\nresult=plan_paths(1)")["calls"]
    assert not policy(
        native, "obs=pyrobot.capture('head').data\nresult=plan_view(None,obs,[0,0,0],'left')"
    )["ok"]
    assert not station.commands


def test_provider_failure_stays_a_policy_result(monkeypatch, native):
    monkeypatch.setenv("ASPIRE_PYROBOT_VISION", "1")
    error = ApiError(ErrorCode.PROVIDER_UNAVAILABLE, "offline")
    monkeypatch.setattr(
        vision.Sam3Provider, "segment_text", lambda *args: SegmentationSet(False, error=error)
    )
    reply = policy(native, "result=segment_text(pyrobot.capture('head').data,'object')")
    assert reply["ok"] and not reply["result"]["ok"]
    assert reply["result"]["error"]["code"] == "provider_unavailable"


def test_activity_is_private_and_attributed(monkeypatch, native, tmp_path):
    from cap_harness.pyrobot.recorder import RunRecorder

    native.recorder = recorder = RunRecorder(tmp_path, {})
    monkeypatch.delenv("ASPIRE_PYROBOT_FEEDBACK", raising=False)
    policy(native, "result=pyrobot.get_state('left')")
    assert "activity" not in json.loads(recorder.events_path.read_text())
    monkeypatch.setenv("ASPIRE_PYROBOT_VISION", "1")
    monkeypatch.setenv("ASPIRE_PYROBOT_FEEDBACK", "1")
    monkeypatch.setattr(vision.Sam3Provider, "segment_text", staticmethod(segment))
    reply = policy(
        native,
        """state=pyrobot.get_state('left')
obs=pyrobot.capture('head').data
seg=segment_text(obs, 'item')
result=mask_to_point_cloud(obs, seg.segmentations[0]).points""",
    )
    assert reply["ok"] and "_activity" not in reply and "activity" not in reply
    items = json.loads(recorder.events_path.read_text().splitlines()[-1])["activity"]
    state, frame, seg, projection = items
    assert state["state"] and state["params"] == {"arm": "left"}
    assert frame["timestamp"] == seg["timestamp"] == projection["timestamp"]
    assert seg["params"] == {"query": "item"} and seg["scores"] == [0.9]
    assert projection["points"] == 2 and "segmentation" not in projection["params"]
    assert seg["overlay"][0]["score"] == 0.9
    assert (recorder.root / "overlays/0002_3.jpg").is_file()
    assert "_masks" not in seg and "overlay" not in reply
    assert [i["index"] for i in items] == [1, 2, 3, 4]
    assert all(i["end_ns"] >= i["start_ns"] and i["elapsed_s"] >= 0 for i in items)
