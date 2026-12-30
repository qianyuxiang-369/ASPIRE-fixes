"""Start a loopback-only SDK server against the G1-swap scene."""

import argparse
import os
from pathlib import Path
import tempfile

from aiohttp import web
from pyrobot_backend.config import DeploymentConfig, SettingsStore
from pyrobot_backend.web import OPERATIONS_KEY, create_app
from scripts.g1_mujoco import FOLDER

from .swap_sim import SwapSimulation


def application(directory, solver_port, robot=None):
    settings = SettingsStore(directory / "settings.json")
    settings.settings["connection"].update(
        kinematic_solver_url=f"http://127.0.0.1:{solver_port}",
        rosbridge_url="ws://127.0.0.1:1",
        multiview_url="",
    )
    config = DeploymentConfig(FOLDER / "profile.json", FOLDER / "model.urdf", directory)
    if robot is None:
        robot = SwapSimulation()
    app = create_app(config, settings_store=settings, robot=robot)
    sdk = app[OPERATIONS_KEY].profile["sdk"]
    sdk.update(
        verified_apis=["get_state", "move_by_pose", "move_to_pose", "set_gripper", "capture"],
        skillhand_gripper=True,
        wrench_frames={},
    )
    if os.environ.get("ASPIRE_PYROBOT_TRAJECTORY") == "1":
        sdk["verified_apis"].append("move_joint_trajectory")
    for name, spec in sdk["cameras"].items():
        spec.update(rgb_camera=name, depth=True, aligned_depth=True)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18094)
    parser.add_argument("--solver-port", type=int, default=18093)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        web.run_app(application(Path(tmp), args.solver_port), host="127.0.0.1", port=args.port)
