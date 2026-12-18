"""S2 size checks use only public masks, intrinsics and metric depth."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from cap_harness.api import CapApi
from cap_harness.contracts import (
    CameraObservation,
    ObjectGeometry,
    Pose,
    Segmentation,
    SegmentationSet,
)
from cap_harness.errors import ErrorCode
from cap_harness.tabletop_s2.perception import casting_geometry_error


def make_api(*masks, embodiment="tabletop_s2"):
    # A 100 mm disk with nonplanar depth inside a much larger background.
    y, x = np.indices((60, 60))
    depth = 1.0 + ((x + y) % 3) * 0.005
    depth[0] = 0.0
    camera = CameraObservation(
        rgb=np.zeros((60, 60, 3), dtype=np.uint8),
        depth_m=depth,
        intrinsics=np.array([[100, 0, 30], [0, 100, 30], [0, 0, 1]]),
        frame="camera/head",
        camera_pose=Pose([0, 0, 0], [1, 0, 0, 0], "base_link"),
    )
    adapter = SimpleNamespace(
        embodiment=embodiment,
        get_observation=Mock(
            return_value=SimpleNamespace(
                cameras={"head": camera}, robot_state=SimpleNamespace(base_frame="base_link")
            )
        ),
    )
    segments = [
        Segmentation(mask, "casting", 0.9 - i * 0.1, "head", camera.frame)
        for i, mask in enumerate(masks)
    ]
    provider = SimpleNamespace(segment_text=Mock(return_value=SegmentationSet(True, segments)))
    api = CapApi(
        adapter,
        segmentation_provider=provider,
        home_joint_positions=np.zeros(7),
        default_camera="head",
    )
    return api, adapter, provider


BACKGROUND = np.ones((60, 60), dtype=bool)
ROWS, COLS = np.indices(BACKGROUND.shape)
DISK = (ROWS - 30) ** 2 + (COLS - 30) ** 2 <= 25
NO_DEPTH = np.zeros_like(BACKGROUND)
NO_DEPTH[0] = True


@pytest.mark.parametrize("query", ["casting", "silver metal disk", "Workpiece", "part", "flywheel"])
def test_reject_background_without_returning_a_motion_target(query):
    api, _, _ = make_api(BACKGROUND, NO_DEPTH)
    result = api.localize_object(query)
    assert not result.ok
    assert result.error.code == ErrorCode.PERCEPTION_FAILED
    assert result.error.details["reason"] == "casting_size_mismatch"
    assert max(result.error.details["extents_m"]) > 0.5
    assert result.geometry is None and result.point_cloud is None


def test_reuse_one_frame_and_select_first_plausible_mask():
    api, adapter, provider = make_api(NO_DEPTH, BACKGROUND, DISK)
    result = api.localize_object("silver circular casting lying flat on the tabletop")
    assert result.ok and result.geometry.frame == "base_link"
    np.testing.assert_array_equal(result.segmentation.mask, DISK)
    assert result.point_cloud.points.shape == (DISK.sum(), 3)
    adapter.get_observation.assert_called_once()
    provider.segment_text.assert_called_once()


def test_no_depth_retains_projection_failure():
    api, _, _ = make_api(NO_DEPTH)
    result = api.localize_object("casting")
    assert result.error.code == ErrorCode.POINT_CLOUD_FAILED


@pytest.mark.parametrize(
    ("embodiment", "query"),
    [
        ("tabletop_s2", "rotary fixture for the casting"),
        ("tabletop_s2", "turntable"),
        ("panda", "casting"),
    ],
)
def test_other_queries_keep_top_mask(embodiment, query):
    api, _, _ = make_api(BACKGROUND, DISK, embodiment=embodiment)
    result = api.localize_object(query)
    assert result.ok
    np.testing.assert_array_equal(result.segmentation.mask, BACKGROUND)


@pytest.mark.parametrize(
    ("extents", "valid"),
    [
        ([5.119, 1.804, 2.316], False),  # Previously accepted full-scene mask
        ([0.087, 0.056, 0.023], False),  # Partial background
        ([0.119, 0.087, 0.095], False),  # Fixture
        ([0.106, 0.096, 0.032], True),
        ([0.029, 0.109, 0.101], True),
    ],
)
def test_casting_box_is_independent_of_axis_order(extents, valid):
    geometry = ObjectGeometry(Pose([0, 0, 0], [1, 0, 0, 0], "camera/head"), extents)
    assert (casting_geometry_error(geometry) is None) == valid
