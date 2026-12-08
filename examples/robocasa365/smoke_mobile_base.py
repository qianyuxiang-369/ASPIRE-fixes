"""RoboCasa365 smoke test 2: Omron mobile base navigation + dynamic post-move perception and arm control."""

ctx = get_task_context()
print("task:", ctx.task_name, "| lang:", ctx.language)

p0 = robocasa365.get_base_pose()
print("initial odom base pose:", [round(v, 4) for v in p0])

nav = robocasa365.navigate_to_pose(-0.15, 0.12, 0.10, max_steps=200)
p1 = robocasa365.get_base_pose()
print("navigate_to_pose ok:", nav.ok, "steps:", nav.steps_executed, "new base:", [round(v, 4) for v in p1])

obs = get_observation()
loc = localize_object(
    "cabinet",
    camera_name="robot0_agentview_center",
    target_frame=obs.robot_state.base_frame,
)
print("post-move localize cabinet ok:", loc.ok, "err:", loc.error)
if loc.ok and loc.geometry is not None:
    print("post-move cabinet center:", [round(float(v), 3) for v in loc.geometry.pose.position])

state = get_robot_state()
cur = state.end_effector_poses["primary"]
fwd_pose = Pose(
    (float(cur.position[0]) + 0.04, float(cur.position[1]), float(cur.position[2]) + 0.03),
    cur.quaternion_wxyz,
    cur.frame,
)
m1 = move_to_pose(fwd_pose, tolerance=0.02, max_steps=120)
print("post-move move_to_pose ok:", m1.ok, "steps:", m1.steps_executed, "err:", m1.error)
