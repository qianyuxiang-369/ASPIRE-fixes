"""RoboDojo adapter, action codec, and task registry."""

from __future__ import annotations

from cap_harness.robodojo.adapter import (
    BASE_FRAME,
    CAMERA_NAMES,
    X5_JOINT_NAMES,
    RoboDojoAdapter,
    close_simulation_app,
)
from cap_harness.robodojo.codec import RoboDojoActionCodec
from cap_harness.robodojo.planning import PLANNER_NAME, RoboDojoPlanner
from cap_harness.robodojo.registry import (
    DIMENSION_TASKS,
    RoboDojoRegistryError,
    RoboDojoTaskMetadata,
    RoboDojoTaskRegistry,
)

__all__ = [
    "BASE_FRAME",
    "CAMERA_NAMES",
    "DIMENSION_TASKS",
    "PLANNER_NAME",
    "X5_JOINT_NAMES",
    "RoboDojoActionCodec",
    "RoboDojoAdapter",
    "RoboDojoPlanner",
    "RoboDojoRegistryError",
    "RoboDojoTaskMetadata",
    "RoboDojoTaskRegistry",
    "close_simulation_app",
]
