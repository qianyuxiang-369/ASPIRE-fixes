"""Action codec for the S2 tabletop workstation: ASPIRE joint space -> MuJoCo position servos.

The public action surface is one 7-joint left arm plus a normalized gripper. The native
surface is the 24-actuator position servo set of ``station.xml``: the seven ``s2_L_*``
joints and the SH3075 pneumatic piston (``pneumatic_drive``, stroke 0..12 mm, routed
through the plant's friction world so the replicate's close/open ramp applies).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

LEFT_JOINT_NAMES = (
    "L_shoulder_pitch_joint",
    "L_shoulder_roll_joint",
    "L_shoulder_yaw_joint",
    "L_elbow_roll_joint",
    "L_elbow_yaw_joint",
    "L_wrist_pitch_joint",
    "L_wrist_roll_joint",
)
JOINT_DIMENSION = len(LEFT_JOINT_NAMES)
JAW_STROKE_M = 0.012
"""Piston travel range (``pneumatic_drive`` ctrlrange 0..0.012 m). The SH3075 piston
*closes* the jaws as it extends: piston 0.000 m = pads open (~107 mm centre gap),
piston 0.012 m = pads closed (~95 mm, the casting diameter). The public gripper
convention stays ASPIRE-normalized: 0 = closed, 1 = open."""
GRIPPER_CLOSED_PISTON_M = JAW_STROKE_M
GRIPPER_OPEN_PISTON_M = 0.0


@dataclass
class TabletopS2Codec:
    """Maps contract-space commands onto the plant's position servos."""

    plant: Any

    def __post_init__(self) -> None:
        model = self.plant.model
        self._arm_actuators = np.array(
            [model.actuator(f"s2_{name}").id for name in LEFT_JOINT_NAMES], dtype=np.int32
        )
        self._jaw_actuator = int(model.actuator("pneumatic_drive").id)
        names = [model.joint(i).name for i in range(model.njnt)]
        self._qpos_adr = np.array(
            [model.joint(name).qposadr[0] for name in LEFT_JOINT_NAMES], dtype=np.int32
        )
        self._qvel_adr = np.array(
            [model.joint(name).dofadr[0] for name in LEFT_JOINT_NAMES], dtype=np.int32
        )
        self._joint_names = names

    # ------------------------------------------------------------------ reads
    def joint_positions(self) -> np.ndarray:
        return np.asarray(self.plant.data.qpos[self._qpos_adr], dtype=np.float64).copy()

    def joint_velocities(self) -> np.ndarray:
        return np.asarray(self.plant.data.qvel[self._qvel_adr], dtype=np.float64).copy()

    def jaw_position_m(self) -> float:
        return float(self.plant.jaw_position())

    def gripper_normalized(self) -> float:
        # piston 0 = open (1.0), piston 0.012 = closed (0.0)
        return float(np.clip(1.0 - self.jaw_position_m() / JAW_STROKE_M, 0.0, 1.0))

    # ------------------------------------------------------------------ writes
    def apply(self, target: np.ndarray, gripper: float | None = None) -> None:
        joints = np.asarray(target, dtype=np.float64).reshape(JOINT_DIMENSION)
        ctrl = self.plant.model.actuator_ctrlrange[self._arm_actuators]
        joints = np.clip(joints, ctrl[:, 0], ctrl[:, 1])
        for actuator, value in zip(self._arm_actuators, joints):
            self.plant.set_controls(int(actuator), float(value))
        if gripper is not None:
            self.apply_gripper(float(gripper))

    def apply_gripper(self, normalized: float) -> None:
        # 0 (closed) -> full stroke 0.012; 1 (open) -> 0.0
        value = (1.0 - float(np.clip(normalized, 0.0, 1.0))) * JAW_STROKE_M
        self.plant.set_controls(self._jaw_actuator, value)

    # ------------------------------------------------------------------ helpers
    def actuator(self, joint_name: str) -> int:
        return int(self.plant.model.actuator(f"s2_{joint_name}").id)
