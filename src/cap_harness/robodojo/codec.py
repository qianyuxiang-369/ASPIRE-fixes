"""Portable RobotAction encoding for RoboDojo dual_x5 arms and grippers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np

from cap_harness.contracts import RobotAction, RobotState

X5_JOINT_DIMENSION = 6
DEFAULT_ARMS: tuple[str, ...] = ("primary", "secondary")

# cap_harness arm names map to RoboDojo's target-arm names assigned in
# RobotManager._set_robot_obs_name: primary is the left x5, secondary the right.
ARMS_TO_ROBODOJO: Mapping[str, str] = MappingProxyType(
    {"primary": "left_arm", "secondary": "right_arm"}
)
ROBODOJO_TO_ARMS: Mapping[str, str] = MappingProxyType(
    {value: key for key, value in ARMS_TO_ROBODOJO.items()}
)

# x5 Assets/Robots/x5/robot_config.yml: gripper_scale [-0.01, 0.044] on joint7,
# gripper_move sign 1 with mimic ["joint8", 1, 0]. Normalized 0 = closed,
# 1 = open (RoboDojo initializes target arms at scale[1], i.e. normalized 1).
DEFAULT_GRIPPER_SCALE: tuple[float, float] = (-0.01, 0.044)
DEFAULT_GRIPPER_SIGN = 1.0
DEFAULT_GRIPPER_MIMIC: tuple[float, float] = (1.0, 0.0)


class RoboDojoCodecError(ValueError):
    """Raised when a RoboDojo action or gripper value cannot be encoded."""


def normalized_gripper_to_native(
    position: float,
    scale: Sequence[float] = DEFAULT_GRIPPER_SCALE,
    sign: float = DEFAULT_GRIPPER_SIGN,
) -> float:
    """Map normalized [0, 1] opening to the joint7 position RoboDojo commands.

    Mirrors EvalEnv.take_action: ``sign == 1`` interpolates scale[0]..scale[1],
    otherwise the interval is reversed.
    """
    low, high = float(scale[0]), float(scale[1])
    value = float(position)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise RoboDojoCodecError("normalized gripper position must be finite in [0, 1]")
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        raise RoboDojoCodecError("gripper scale must be finite and ordered")
    if float(sign) == 1.0:
        return value * (high - low) + low
    return (1.0 - value) * (high - low) + low


def native_gripper_to_normalized(
    native: float,
    scale: Sequence[float] = DEFAULT_GRIPPER_SCALE,
    sign: float = DEFAULT_GRIPPER_SIGN,
) -> float:
    """Inverse of :func:`normalized_gripper_to_native`, as used by ObsManager."""
    low, high = float(scale[0]), float(scale[1])
    value = float(native)
    if not np.isfinite(value):
        raise RoboDojoCodecError("native gripper position must be finite")
    if high <= low:
        raise RoboDojoCodecError("gripper scale must be finite and ordered")
    if float(sign) == 1.0:
        normalized = (value - low) / (high - low)
    else:
        normalized = (high - value) / (high - low)
    return float(np.clip(normalized, 0.0, 1.0))


def gripper_command(
    position: float,
    scale: Sequence[float] = DEFAULT_GRIPPER_SCALE,
    sign: float = DEFAULT_GRIPPER_SIGN,
    mimic: Sequence[float] = DEFAULT_GRIPPER_MIMIC,
) -> list[float]:
    """Return the ``[joint7, joint8]`` command pair for a normalized opening.

    Mirrors EvalEnv.take_action with ``mimic = (slope, offset)`` from
    ``gripper_move["mimic"][1:]``: the mimic joint is ``joint7 * slope + offset``.
    """
    native = normalized_gripper_to_native(position, scale, sign)
    return [native, native * float(mimic[0]) + float(mimic[1])]


class RoboDojoActionCodec:
    """Encode cap_harness RobotActions into RoboDojo control dictionaries."""

    def __init__(
        self,
        arms: Sequence[str] = DEFAULT_ARMS,
        *,
        gripper_scale: Sequence[float] = DEFAULT_GRIPPER_SCALE,
        gripper_sign: float = DEFAULT_GRIPPER_SIGN,
        gripper_mimic: Sequence[float] = DEFAULT_GRIPPER_MIMIC,
    ) -> None:
        self.arms = tuple(arms)
        unknown = [arm for arm in self.arms if arm not in ARMS_TO_ROBODOJO]
        if unknown:
            raise RoboDojoCodecError(f"unknown RoboDojo arms: {unknown}")
        if len(set(self.arms)) != len(self.arms):
            raise RoboDojoCodecError("duplicate RoboDojo arms")
        self.gripper_scale = (float(gripper_scale[0]), float(gripper_scale[1]))
        self.gripper_sign = float(gripper_sign)
        self.gripper_mimic = (float(gripper_mimic[0]), float(gripper_mimic[1]))

    @staticmethod
    def arm_key(arm: str) -> str:
        """RoboDojo control key for an arm's joints (``process_name`` of arm_name)."""
        try:
            robodojo_arm = ARMS_TO_ROBODOJO[arm]
        except KeyError as exc:
            raise RoboDojoCodecError(f"unknown arm {arm!r}") from exc
        return f"{robodojo_arm}_joint_state"

    @staticmethod
    def gripper_key(arm: str) -> str:
        """RoboDojo control key for an arm's gripper (``process_name`` of gripper_name)."""
        try:
            robodojo_arm = ARMS_TO_ROBODOJO[arm]
        except KeyError as exc:
            raise RoboDojoCodecError(f"unknown arm {arm!r}") from exc
        return f"{robodojo_arm.replace('_arm', '_ee')}_joint_state"

    def control_keys(self) -> dict[str, tuple[str, str]]:
        """Map each cap_harness arm to its ``(arm_key, gripper_key)`` pair."""
        return {arm: (self.arm_key(arm), self.gripper_key(arm)) for arm in self.arms}

    def encode(
        self,
        action: RobotAction,
        current_state: RobotState,
    ) -> dict[str, dict[str, Any]]:
        """Encode one RobotAction into a complete two-arm ``control_info`` dict.

        Arms absent from the action hold their measured position so the returned
        command always drives every configured arm, matching RoboDojo's
        requirement that one action command all target arms.
        """
        if not isinstance(action, RobotAction) or not isinstance(current_state, RobotState):
            raise RoboDojoCodecError("action and current_state must be typed contract values")
        unknown = set(action.arms) - set(self.arms)
        if unknown:
            raise RoboDojoCodecError(f"unknown RoboDojo arms: {sorted(unknown)}")

        control_info: dict[str, dict[str, Any]] = {}
        for arm in self.arms:
            arm_key, gripper_key = self.arm_key(arm), self.gripper_key(arm)
            command = action.arms.get(arm)
            if command is None:
                joints = np.asarray(current_state.joint_positions[arm], dtype=np.float64)
                gripper = float(current_state.gripper_positions[arm])
            else:
                joints = np.asarray(command.target, dtype=np.float64)
                gripper = (
                    float(command.gripper_position)
                    if command.gripper_position is not None
                    else float(current_state.gripper_positions[arm])
                )
            if joints.shape != (X5_JOINT_DIMENSION,) or not bool(np.all(np.isfinite(joints))):
                raise RoboDojoCodecError(
                    f"arm {arm!r} target must be a finite {X5_JOINT_DIMENSION}-vector"
                )
            control_info[arm_key] = {"position": joints}
            control_info[gripper_key] = {
                "position": gripper_command(gripper, self.gripper_scale, self.gripper_sign, self.gripper_mimic)
            }
        return control_info

    def encode_action_dict(
        self,
        action: RobotAction,
        current_state: RobotState,
    ) -> dict[str, np.ndarray]:
        """Encode into EvalEnv's validated action-dict format (normalized grippers)."""
        control_info = self.encode(action, current_state)
        action_dict: dict[str, np.ndarray] = {}
        for arm in self.arms:
            arm_key, gripper_key = self.arm_key(arm), self.gripper_key(arm)
            action_dict[arm_key] = np.asarray(control_info[arm_key]["position"], dtype=np.float64)
            action_dict[gripper_key] = np.asarray(
                [
                    native_gripper_to_normalized(
                        control_info[gripper_key]["position"][0],
                        self.gripper_scale,
                        self.gripper_sign,
                    )
                ],
                dtype=np.float64,
            )
        return action_dict

    def measured_gripper(self, native_positions: Sequence[float]) -> float:
        """Normalize a measured ``[joint7, joint8]`` pair into [0, 1]."""
        joints = np.asarray(native_positions, dtype=np.float64)
        if joints.size == 0:
            raise RoboDojoCodecError("measured gripper joints must not be empty")
        return native_gripper_to_normalized(
            float(joints[0]), self.gripper_scale, self.gripper_sign
        )


__all__ = [
    "ARMS_TO_ROBODOJO",
    "DEFAULT_ARMS",
    "DEFAULT_GRIPPER_MIMIC",
    "DEFAULT_GRIPPER_SCALE",
    "DEFAULT_GRIPPER_SIGN",
    "ROBODOJO_TO_ARMS",
    "X5_JOINT_DIMENSION",
    "RoboDojoActionCodec",
    "RoboDojoCodecError",
    "gripper_command",
    "native_gripper_to_normalized",
    "normalized_gripper_to_native",
]
