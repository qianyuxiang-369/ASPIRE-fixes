"""G1 tool convention and ASPIRE Contact-GraspNet frame conversions."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sdk = pytest.importorskip("pyrobot_sdk")
pytest.importorskip("requests")

from cap_harness.contracts import GraspCandidate, GraspSet, PointCloud, Pose  # noqa: E402
from cap_harness.errors import ApiError, ErrorCode  # noqa: E402
from cap_harness.pyrobot import grasps  # noqa: E402


def test_native_frame_and_asymmetric_contact(monkeypatch):
    camera = sdk.Observation(
        np.zeros((1, 1, 3), np.uint8), None, sdk.Pose6D(1, 2, 3, 0, 0, 1, 0), None, "wrist", 1.0
    )
    point = PointCloud([[1, 2, 4]], "base_link")

    def model(self, target, *, scene_point_cloud, max_candidates):
        np.testing.assert_allclose(target.points, [[0.0, 0.0, 1.0]])
        assert target.frame == scene_point_cloud.frame == "wrist@1.0"
        assert max_candidates == 12
        # Native provider converted the parallel-jaw frame by local Rz(+90).
        g = GraspCandidate(
            Pose([0, 0, 1], [1, 0, 0, 0], target.frame),
            0.7,
            0.08,
            metadata={"contact_point": [0, 0.02, 1.09]},
        )
        return GraspSet(True, [g])

    monkeypatch.setattr(grasps.ContactGraspNetProvider, "generate_grasps", model)
    response = grasps.contact_grasps(point, scene_point_cloud=point, view=camera, max_candidates=12)
    g = response.grasps[0]
    assert g.frame == "base_link" and g.width_m == 0.08
    np.testing.assert_allclose(g.metadata["contact_point"], [1, 1.98, 4.09])
    offset = [0.01, 0.02, 0.03]
    paths = grasps.grasp_paths(response, offset, standoff=[0.05, 0])
    assert paths.shape == (2, 2, 7)
    for sign, path in zip([1, -1], paths):
        rot = Rotation.from_quat(path[:, 3:])
        np.testing.assert_allclose(rot.apply([0, 1, 0]), [[0, 0, 1]] * 2, atol=1e-10)
        np.testing.assert_allclose(rot.apply([0, 0, 1]), [[0, sign, 0]] * 2, atol=1e-10)
        np.testing.assert_allclose(path[:, :3] + rot.apply(offset), [[1, 2, 4.04], [1, 2, 4.09]])
    with pytest.raises(ValueError, match="pose"):
        grasps.contact_grasps(point, view=replace(camera, camera_pose=None))
    with pytest.raises(ValueError, match="base_link"):
        grasps.contact_grasps(replace(point, frame="optical"))


def test_empty_set_and_tool_axes(monkeypatch):
    empty = GraspSet(False, error=ApiError(ErrorCode.NO_GRASP, "no candidate"))
    monkeypatch.setattr(grasps.ContactGraspNetProvider, "generate_grasps", lambda *a, **k: empty)
    result = grasps.contact_grasps(PointCloud([[1, 2, 3]], "base_link"))
    assert result is empty
    assert grasps.grasp_paths(result, [0, 0, 0]).shape == (0, 1, 7)
    with pytest.raises(ValueError, match="axes"):
        grasps.grasp_paths(result, [0, 0, 0], tool_closing=[0, 1, 0])
    contact = GraspCandidate(Pose([0, 0, 0], [1, 0, 0, 0], "base_link"), 0.5, 0.08)
    with pytest.raises(ValueError, match="contacts"):
        grasps.grasp_paths(GraspSet(True, [contact]), [0, 0, 0])
