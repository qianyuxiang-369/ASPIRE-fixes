"""S2 tabletop workstation benchmark adapter (scene_v6c / iw006)."""

from .adapter import TabletopS2Adapter
from .kinematics import TabletopS2IKProvider, TabletopS2Kinematics
from .registry import (
    TabletopS2RegistryError,
    TabletopS2TaskMetadata,
    TabletopS2TaskRegistry,
)

__all__ = [
    "TabletopS2Adapter",
    "TabletopS2IKProvider",
    "TabletopS2Kinematics",
    "TabletopS2RegistryError",
    "TabletopS2TaskMetadata",
    "TabletopS2TaskRegistry",
]
