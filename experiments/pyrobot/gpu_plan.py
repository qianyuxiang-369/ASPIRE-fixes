"""Optional loopback planner for G1. Run in .venv-curobo, without a robot connection."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.scene import Cuboid, Scene
from curobo.types import GoalToolPose, JointState
import numpy as np
import torch

from cap_harness.providers.curobo import service as api

if __name__ == "__main__":
    sys.path[:0] = [
        str(Path(__file__).parent),
        str(Path(__file__).resolve().parents[2] / "scripts"),
    ]

from g1_model import robot_config
from pyrobot_swap.tool import hand_spheres
from trajectory import payload_spheres, resample, sample_joints

SLOTS = 128


def _cuda(values):
    return torch.as_tensor(values, dtype=torch.float32, device="cuda")


def _world(boxes):
    obstacles = []
    for i, box in enumerate(boxes):
        lo, hi = np.asarray(box).reshape(2, 3)
        obstacles.append(
            Cuboid(
                name=str(i), pose=[*((lo + hi) / 2), 1, 0, 0, 0], dims=(hi - lo + 0.006).tolist()
            )
        )
    return Scene(cuboid=obstacles)


class Planner:
    """Own all mutable CUDA state in one sequential service worker."""

    def __init__(self, repos, directory, spheres):
        self.backend = repos / "pyrobotool_backend"
        self.assets = repos / "pyrobot-sdk/examples/G1-swap"
        profile = json.loads((self.backend / "configs/robots/agibot_g1/profile.json").read_bytes())
        self.tips = profile["ee_links"]
        self.groups = profile["motors"]["groups"]
        self.directory, self.spheres = directory, spheres
        self.cache = {}

    def model(self, arm, posture, opening, payload):
        names = self.groups[arm]["joints"]
        lock = {k: v for k, v in posture.items() if k not in names}
        saved, mp = self.cache.get(arm, (None, None))
        hand = hand_spheres(self.assets, opening)
        # Locked joints are baked into the chain by cuRobo. Rebuild on
        # posture changes, but not for roundoff in the measured FK fit.
        if saved is None or any(abs(v - saved[k]) > 1e-8 for k, v in lock.items()):
            model = robot_config(
                self.backend,
                self.directory / arm,
                self.spheres,
                left_hand=hand,
                active=arm,
                positions=posture,
                payload_slots=SLOTS,
            )
            config = MotionPlannerCfg.create(
                robot=model,
                collision_cache={"cuboid": 64},
                position_tolerance=0.0005,
                orientation_tolerance=0.001,
                self_collision_check=True,
            )
            mp = MotionPlanner(config)
            if list(mp.joint_names) != names:
                raise ValueError("cuRobo and Backend arm order differ")
            mp.warmup(enable_graph=True, num_warmup_iterations=2)
            self.cache[arm] = lock, mp
        kin = mp.kinematics.config.kinematics_config
        kin.update_link_spheres(self.tips["left"], _cuda(hand))
        kin.update_link_spheres("payload", _cuda(payload_spheres(payload, SLOTS)))
        mp.clear_scene_cache()
        mp.reset_seed()
        return mp

    def plan(self, arm, posture, opening, payload, boxes, start, target):
        mp = self.model(arm, posture, opening, payload)
        if boxes:
            mp.update_world(_world(boxes))
        initial = JointState.from_position(_cuda([start]), joint_names=mp.joint_names)
        pose = api._pose(
            api.Target(type="pose", position=target[:3], quaternion_wxyz=[target[6], *target[3:6]])
        )
        goal = GoalToolPose.from_poses(
            {self.tips[arm]: pose}, ordered_tool_frames=list(mp.tool_frames)
        )
        result = mp.plan_pose(goal, initial, max_attempts=2)
        try:
            full, dt, names = api._trajectory(result, planner=mp, current=initial)
        except api.HTTPException as exc:
            return {"failure": exc.detail}
        q = full[:, [names.index(n) for n in mp.joint_names]]
        if not np.isfinite(q).all() or not np.allclose(q[0], start, atol=1e-5, rtol=0):
            return {"failure": "invalid trajectory or different start"}
        q[0] = start
        path, durations = resample(q, dt)
        samples = sample_joints(path, 0.003)
        if not mp.graph_planner.check_samples_feasibility(_cuda(samples)).all().item():
            return {"failure": "retimed path violates cuRobo constraints"}
        return dict(
            points=path[1:].tolist(),
            durations=durations.tolist(),
            samples=len(samples),
            raw_steps=len(q) - 1,
            raw_dt=dt,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repos", type=Path)
    parser.add_argument("spheres", type=Path)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    app = api.FastAPI(title="ASPIRE PyRobot G1 planner")
    api.install_service_runtime(app)
    raw = args.spheres.read_bytes()
    model_id = hashlib.sha256(raw).hexdigest()
    with tempfile.TemporaryDirectory() as directory:
        planner = Planner(args.repos.resolve(), Path(directory), json.loads(raw))

        @app.get("/model")
        async def model():
            return {"spheres_sha256": model_id}

        @app.post("/plan")
        async def plan(request: dict):
            return {"spheres_sha256": model_id, **planner.plan(**request)}

        api.uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
