"""RoboCasa365 smoke test 1: perception (SAM3), 4 cameras, PyRoki arm pose move, and gripper."""

ctx = get_task_context()
meta = robocasa365.get_task_metadata()
ctrl = robocasa365.get_controller_metadata()
print("task:", ctx.task_name, "| lang:", ctx.language)
print("meta keys:", sorted(meta), "| ctrl dim:", ctrl["action_dimension"])

obs = get_observation()
print("cameras:", sorted(obs.cameras))
print("base_frame:", obs.robot_state.base_frame)

loc = localize_object(
    "microwave",
    camera_name="robot0_agentview_center",
    target_frame=obs.robot_state.base_frame,
)
print("localize microwave ok:", loc.ok, "err:", loc.error)
if loc.ok and loc.geometry is not None:
    print("microwave center:", [round(float(v), 3) for v in loc.geometry.pose.position])

g_open = open_gripper()
print("open_gripper ok:", g_open.ok)

state = get_robot_state()
cur = state.end_effector_poses["primary"]
up_pose = Pose(
    (float(cur.position[0]), float(cur.position[1]), float(cur.position[2]) + 0.05),
    cur.quaternion_wxyz,
    cur.frame,
)
m1 = move_to_pose(up_pose, tolerance=0.02, max_steps=120)
print("move_to_pose +5cm ok:", m1.ok, "steps:", m1.steps_executed, "err:", m1.error)

g_close = close_gripper()
print("close_gripper ok:", g_close.ok)
open_gripper()
