"""Portable RobotAction and mobile-base encoding for RoboCasa365 PandaOmron."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from cap_harness.contracts import RobotAction, RobotState


DEFAULT_SPLIT_INDEXES: Mapping[str, tuple[int, int]] = {
    "right": (0, 7),
    "right_gripper": (7, 8),
    "base": (8, 11),
    "torso": (11, 12),
}
DEFAULT_ACTION_DIMENSION = 13


class RoboCasa365ActionCodec:
    """Encode arm joint targets, gripper, and Omron mobile base for one simulator tick."""

    def __init__(
        self,
        arms: Sequence[str] = ("primary",),
        *,
        control_frequency: float = 20.0,
        action_spec: Sequence[Any] | None = None,
        split_indexes: Mapping[str, tuple[int, int]] | None = None,
        dimension: int = DEFAULT_ACTION_DIMENSION,
    ) -> None:
        self.arms = tuple(arms)
        if self.arms != ("primary",):
            raise ValueError("RoboCasa365 PandaOmron supports single arm ('primary',)")
        self.control_frequency = float(control_frequency)
        if not np.isfinite(self.control_frequency) or self.control_frequency <= 0:
            raise ValueError("control_frequency must be positive and finite")
        self.split_indexes = {
            str(key): (int(bounds[0]), int(bounds[1]))
            for key, bounds in (split_indexes or DEFAULT_SPLIT_INDEXES).items()
        }
        for required in ("right", "right_gripper", "base", "torso"):
            if required not in self.split_indexes:
                raise ValueError(f"missing RoboCasa365 action split index for {required!r}")
        self.dimension = int(dimension)
        self._bounds = self.validate_action_spec(action_spec) if action_spec is not None else None

    def validate_action_spec(self, action_spec: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
        if len(action_spec) != 2:
            raise ValueError("action_spec must contain (low, high)")
        low = np.asarray(action_spec[0], dtype=np.float64)
        high = np.asarray(action_spec[1], dtype=np.float64)
        if low.shape != (self.dimension,) or high.shape != (self.dimension,):
            raise ValueError(f"RoboCasa365 action bounds must have shape ({self.dimension},)")
        if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)) or np.any(low > high):
            raise ValueError("RoboCasa365 action bounds must be finite and ordered")
        return low.copy(), high.copy()

    @staticmethod
    def normalized_gripper_to_native(position: float) -> float:
        value = float(position)
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("gripper position must be in [0, 1]")
        return 1.0 - 2.0 * value

    def encode(
        self,
        action: RobotAction,
        current_state: RobotState,
        *,
        joint_targets: dict[str, np.ndarray] | None = None,
        gripper_targets: dict[str, float] | None = None,
        base_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        torso_delta: float = 0.0,
        base_mode: float = -1.0,
        action_spec: Sequence[Any] | None = None,
    ) -> np.ndarray:
        if not isinstance(action, RobotAction) or not isinstance(current_state, RobotState):
            raise ValueError("action and current_state must be typed contract values")
        unknown = set(action.arms) - set(self.arms)
        if unknown:
            raise ValueError(f"unknown RoboCasa365 arms: {sorted(unknown)}")
        base_vec = np.asarray(base_velocity, dtype=np.float64)
        if base_vec.shape != (3,) or not bool(np.all(np.isfinite(base_vec))):
            raise ValueError("base_velocity must be a finite 3-vector (vx, vy, vyaw)")

        encoded = np.zeros(self.dimension, dtype=np.float64)
        current = current_state.joint_positions["primary"]
        command = action.arms.get("primary")
        arm_targets = joint_targets or {}
        targets = gripper_targets or {}
        target = arm_targets.get("primary", current) if command is None else command.target
        gripper = (
            targets.get("primary", current_state.gripper_positions["primary"])
            if command is None or command.gripper_position is None
            else command.gripper_position
        )

        r_lo, r_hi = self.split_indexes["right"]
        encoded[r_lo:r_hi] = (target - current) * self.control_frequency

        g_lo, g_hi = self.split_indexes["right_gripper"]
        encoded[g_lo:g_hi] = self.normalized_gripper_to_native(gripper)

        b_lo, b_hi = self.split_indexes["base"]
        encoded[b_lo:b_hi] = base_vec

        t_lo, t_hi = self.split_indexes["torso"]
        encoded[t_lo:t_hi] = float(torso_delta)

        # Last dimension switches HybridMobileBase update_wrt_origin (-1=arm, +1=base).
        if self.dimension > max(r_hi, g_hi, b_hi, t_hi):
            encoded[-1] = float(base_mode)

        bounds = self._bounds if action_spec is None else self.validate_action_spec(action_spec)
        if bounds is None:
            raise ValueError("RoboCasa365 action bounds are required")
        return np.clip(encoded, bounds[0], bounds[1])


__all__ = ["DEFAULT_ACTION_DIMENSION", "DEFAULT_SPLIT_INDEXES", "RoboCasa365ActionCodec"]
