r"""RoboDojo Isaac Sim end-to-end smoke test (opt-in, needs GPU and Assets).

Runs the full lifecycle of one ``stack_bowls`` episode against the real Isaac Sim
stack: AppLauncher boot, config assembly, Eval_Layout reset, calibrated
observation capture, stepping, and teardown. Keep it opt-in so the default unit
suite stays GPU-free and never competes with other sessions for the H100.

Run from a scratch directory (the native ObsManager writes under ``save_dir``):

    conda run -n RoboDojo python tests/test_robodojo_smoke.py        # preferred (plain process)

or under pytest:

    ROBODOJO_GPU_SMOKE=1 conda run -n RoboDojo python -m pytest \\
        /workspace/xqy/ASPIRE/tests/test_robodojo_smoke.py -x -q
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("ROBODOJO_GPU_SMOKE") != "1",
    reason="opt-in GPU smoke test; set ROBODOJO_GPU_SMOKE=1 after checking nvidia-smi",
)


def _run_stack_bowls_full_lifecycle(*, close_app: bool = True) -> None:
    from cap_harness.contracts import ArmCommand, RobotAction
    from cap_harness.robodojo import RoboDojoAdapter, close_simulation_app

    adapter = RoboDojoAdapter()
    try:
        observation = adapter.reset("stack_bowls", 0)
        assert set(observation.cameras) == {"cam_head", "cam_left_wrist", "cam_right_wrist"}
        for name, camera in observation.cameras.items():
            assert camera.rgb.ndim == 3 and camera.rgb.shape[2] == 3, name
            assert camera.rgb.dtype == np.uint8, name
            assert camera.depth_m.shape == camera.rgb.shape[:2], name
            assert bool(np.all(np.isfinite(camera.depth_m))), name
            assert bool(np.all(camera.depth_m >= 0.0)), name
            assert camera.intrinsics[0, 0] > 0.0, name
            assert float(camera.intrinsics[2, 2]) == pytest.approx(1.0), name
            assert camera.camera_pose.frame == adapter.BASE_FRAME, name

        state = observation.robot_state
        assert set(state.arms) == {"primary", "secondary"}
        for arm in state.arms:
            assert state.joint_positions[arm].shape == (6,)
            assert bool(np.all(np.isfinite(state.joint_positions[arm])))
            assert bool(np.all(np.isfinite(state.joint_velocities[arm])))
            assert 0.0 <= state.gripper_positions[arm] <= 1.0
            assert state.end_effector_poses[arm].frame == adapter.BASE_FRAME

        context = adapter.get_task_context()
        assert context.task_name == "stack_bowls"
        assert context.suite_name == "generalization"
        assert context.language.strip(), "runtime instruction from DescManager expected"
        assert adapter.num_layouts == 25

        hold = RobotAction(
            arms={
                arm: ArmCommand(
                    "joint_position",
                    np.array(state.joint_positions[arm], copy=True),
                    float(state.gripper_positions[arm]),
                    embodiment="robodojo",
                )
                for arm in state.arms
            }
        )
        stepped = adapter.step(hold)
        assert stepped.ok, stepped.error
        assert stepped.observation is not None
        assert stepped.observation.robot_state.joint_positions["primary"].shape == (6,)

        gripped = adapter.set_gripper(0.0, arm="primary")
        assert gripped.ok, gripped.error

        # Reward machinery runs end to end (task predicate evaluation).
        adapter.check_success()

        planning = adapter.get_planning_context()
        assert planning.joint_names["primary"] == (
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
        )
        assert planning.end_effector_links["primary"] == "link6"
    finally:
        adapter.close()
        if close_app:
            close_simulation_app()


def test_stack_bowls_full_lifecycle() -> None:
    # Thin wrapper keeps pytest happy (no default-valued test parameter, which
    # ruff's PT028 forbids and pytest would otherwise treat as a fixture).
    _run_stack_bowls_full_lifecycle()


if __name__ == "__main__":
    # Isaac Sim's Kit kernel is far more reliable in a plain process than under
    # pytest's capture and exit handlers; use this script mode for smoke runs.
    # Kit teardown can leave non-daemon threads alive in headless containers, so
    # once validation prints, hard-exit instead of relying on interpreter exit.
    _run_stack_bowls_full_lifecycle(close_app=False)
    print("ROBODOJO SMOKE OK", flush=True)
    os._exit(0)
