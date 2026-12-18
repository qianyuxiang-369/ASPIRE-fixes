"""Observation-only plausibility checks for the S2 workpiece."""

from collections.abc import Iterable
import re

from cap_harness.contracts import LocalizationResult, ObjectGeometry
from cap_harness.errors import ApiError, ErrorCode


def is_casting_query(query: str) -> bool:
    """Keep fixture and feature queries outside the whole-workpiece size check."""
    words = set(re.findall(r"[a-z]+", query.casefold()))
    if words & {"fixture", "pin", "pins", "hole", "bore", "spindle", "turntable", "rotary"}:
        return False
    return bool(words & {"casting", "workpiece", "flywheel", "disk", "disc"}) or words == {"part"}


def casting_geometry_error(geometry: ObjectGeometry) -> ApiError | None:
    """Reject background, fragments and implausibly thick masks, in any camera frame."""
    # The public 95 mm disk can be partially occluded and stereo edge pixels
    # inflate its box. Use broad bounds on the *measured* PCA dimensions.
    thin, minor, major = sorted(float(x) for x in geometry.extents)
    if 0.070 <= minor <= major <= 0.135 and thin <= 0.045:
        return None
    return ApiError(
        ErrorCode.PERCEPTION_FAILED,
        f"Observed box {major:.3f} x {minor:.3f} x {thin:.3f} m is inconsistent with "
        "the 0.095 m casting. Re-observe or refine the segmentation query before moving.",
        details={"reason": "casting_size_mismatch", "extents_m": [major, minor, thin]},
    )


def select_casting(candidates: Iterable[LocalizationResult]) -> LocalizationResult:
    """Try masks in provider order. Report the top failure if all are rejected."""
    first_failure = None
    for candidate in candidates:
        if candidate.ok and candidate.geometry is not None:
            error = casting_geometry_error(candidate.geometry)
            if error is None:
                return candidate
            if first_failure is None:
                first_failure = LocalizationResult(
                    ok=False, segmentation=candidate.segmentation, error=error
                )
        elif first_failure is None:
            first_failure = candidate
    # SegmentationSet guarantees at least one mask for a successful query.
    if first_failure is None:
        raise ValueError("expected at least one casting candidate")
    return first_failure
