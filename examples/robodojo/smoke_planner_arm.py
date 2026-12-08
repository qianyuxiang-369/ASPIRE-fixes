"""RoboDojo smoke test: cameras, dual-arm state, cuRobo IK + pose plan, gripper."""

ctx = get_task_context()
meta = robodojo.get_task_metadata()
ctrl = robodojo.get_controller_metadata()
print("task:", ctx.task_name, "| lang:", ctx.language)
print("arms:", ctrl["arm_names"], "| joints:", ctrl["joint_names"])
print("cameras:", ctrl["camera_names"], "| base_frame:", ctrl["base_frame"])

obs = get_observation()
print("observed cameras:", sorted(obs.cameras))
state = obs.robot_state
cur = state.end_effector_poses["primary"]
print("primary ee:", [round(float(v), 3) for v in cur.position])

target = Pose(
    (float(cur.position[0]), float(cur.position[1]), float(cur.position[2]) + 0.03),
    cur.quaternion_wxyz,
    cur.frame,
)
ik = solve_ik(target, arm="primary")
print(
    "solve_ik ok:", ik.ok,
    "joints:", None if not ik.ok else [round(float(v), 3) for v in ik.joint_positions],
)

plan = plan_motion(target, arm="primary")
print("plan_motion ok:", plan.ok, "err:", plan.error)

moved = move_to_pose(target, tolerance=0.02, max_steps=120)
print("move_to_pose +3cm ok:", moved.ok, "steps:", moved.steps_executed, "err:", moved.error)

closed = close_gripper()
print("close_gripper ok:", closed.ok)
open_gripper()
