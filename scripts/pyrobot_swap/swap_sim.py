"""MuJoCo device for the unified G1 backend. No real robot transport."""

import asyncio
import json
import math
import os
from pathlib import Path
import time

import mujoco as mj
import numpy as np
from pyrobot_backend.robot_actions import hand_endpoints, opening_ratio
from scripts.g1_mujoco import FOLDER, MujocoG1

from .tool import CLOSED_ANGLE

REPOS = Path(
    os.environ.get("PYROBOT_REPOS", Path(__file__).resolve().parents[2] / ".venv-pyrobot/repos")
)
SCENE = REPOS / "pyrobot-sdk/examples/G1-swap/scene.xml"


class SwapSimulation(MujocoG1):
    def __init__(self):
        self.calibration = json.loads((FOLDER / "camera_calibration.json").read_text())
        spec = mj.MjSpec.from_file(str(SCENE))
        for name, cam in self.calibration.items():
            r = np.asarray(cam["rotation_matrix"])
            spec.body(cam["mount"]).add_camera(
                name=name, pos=cam["translation_vector"], xyaxes=np.r_[r[:, 0], -r[:, 1]], fovy=85
            )
        self.model = model = spec.compile()
        # Same kinematic robot and dynamic objects as run.py.
        self.robot_size = next(
            i for i, kind in enumerate(model.jnt_type) if kind == mj.mjtJoint.mjJNT_FREE
        )
        robot = slice(self.robot_size)
        model.jnt_stiffness[robot] = 0
        model.dof_damping[robot] = 0
        model.dof_armature[robot] = 100
        self.data = mj.MjData(model)
        mj.mj_setConst(model, self.data)
        mj.mj_resetData(model, self.data)
        mj.mj_step(model, self.data, round(0.6 / model.opt.timestep))
        mj.mj_forward(model, self.data)
        self.profile = json.loads((FOLDER / "profile.json").read_text())
        self.groups = self.profile["motors"]["groups"]
        self.closed, self.opened = hand_endpoints(self.profile, "left")
        self.fingers = [
            model.joint(n).qposadr[0] for n in ("thumb", "finger1", "finger2", "finger3", "finger4")
        ]
        self.on_step = None
        self.red_origin = model.body("red").pos.copy()
        self.motion_steps = 0
        self.max_steps = None
        self.truncated = False
        self.active = None
        self.renderers = {}

    async def state(self):
        def read(group):
            return [float(self.data.joint(j).qpos[0]) for j in self.groups[group]["joints"]]

        bend = self.data.joint("thumb").qpos[0] / CLOSED_ANGLE
        states = dict(
            arm_joint_states=read("left") + read("right"),
            waist_joint_states=read("waist"),
            head_joint_states=read("head"),
            left_ee_states=(self.opened + bend * (self.closed - self.opened)).tolist(),
            right_ee_states=None,
        )
        return {"states": states, "timestamps": {"arms": time.time_ns()}}

    def _bend(self, targets):
        if set(targets) == {"left"}:
            ratio = opening_ratio(self.profile, "left", targets["left"])
            if ratio is not None:
                return (1 - ratio) * CLOSED_ANGLE
        raise ValueError("Only coupled opening of the left hand is articulated")

    async def skillhand(self, targets, duration_s):
        goal = self.data.qpos[: self.robot_size].copy()
        try:
            goal[self.fingers] = self._bend(targets)
        except ValueError as exc:
            return {"result": False, "message": str(exc)}
        return await self.interpolate(goal, duration_s)

    async def execute_g1_joint_trajectory(self, body, seed):
        """Consume the official Backend's validated single-arm stream on the physics clock."""
        arms = ("left", "right")
        for side in arms:
            for name in self.groups[side]["joints"]:
                if abs(self.data.joint(name).qpos[0] - seed[name]) > 0.001:
                    return {"result": False, "message": "Arms changed since the SDK snapshot"}
        group = next(self.groups[s] for s in arms if self.groups[s]["trajectory_key"] in body)
        indices = [self.model.joint(j).qposadr[0] for j in group["joints"]]
        rows = body[group["trajectory_key"]]["values"]
        # Reject an unsupported effector before the first waypoint. No partial execution.
        try:
            events = {
                e["after_waypoint"]: (self._bend(e["targets"]), e["duration_s"])
                for e in body.get("hand_events", ())
            }
        except ValueError as exc:
            return {"result": False, "message": str(exc)}

        def segments():
            goal = self.data.qpos[: self.robot_size].copy()
            for i, (row, duration) in enumerate(
                zip(rows, body["segment_durations_s"], strict=True)
            ):
                goal[indices] = row
                yield goal, duration
                if i in events:
                    goal[self.fingers], hand_duration = events[i]
                    yield goal, hand_duration

        return await self._play(segments(), smooth=False)

    def step(self, pose):
        # Prescribe robot joints only. Never overwrite object velocity or pose.
        d, m = self.data, self.model
        q = d.qpos[: self.robot_size]
        v = d.qvel[: self.robot_size]
        v[:] = (pose - q) / m.opt.timestep
        q[:] = pose
        mj.mj_step(m, d)
        q[:] = pose
        v[:] = 0
        if self.on_step is not None:
            self.on_step(self)

    async def interpolate(self, goal, duration):
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid duration")
        return await self._play([(goal, duration)], smooth=True)

    async def _play(self, segments, *, smooth):
        if self.active:
            raise ValueError("Busy or invalid duration")
        self.active = asyncio.Event()
        try:
            for goal, duration in segments:
                start = self.data.qpos[: self.robot_size].copy()
                delta = goal[: self.robot_size] - start
                count = max(1, round(duration / self.model.opt.timestep))
                for i in range(1, count + 1):
                    if self.max_steps is not None and self.motion_steps >= self.max_steps:
                        self.truncated = True
                        return {"result": False, "message": "Simulator step limit reached"}
                    if self.active.is_set():
                        return {"result": False, "cancelled": True}
                    t = i / count
                    self.step(start + delta * (t * t * (3 - 2 * t) if smooth else t))
                    self.motion_steps += 1
                    if i % 5 == 0:
                        await asyncio.sleep(0)
            return {"result": True}
        finally:
            mj.mj_forward(self.model, self.data)
            self.active = None

    async def capture_observation(self, camera):
        frame = await super().capture_observation(camera)
        # Unlike the stock backend, the cabinet scene has a raised, fixed base.
        for key, offset in zip("xyz", self.data.body("base_link").xpos):
            frame["camera_pose"][key] -= float(offset)
        return frame
