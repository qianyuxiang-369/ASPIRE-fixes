# cap_run_program(code=...). One request, independent sample timestamps.
sample = pyrobot.get_state(arm="dual")
difference = None
if sample.success:
    left, right = sample.data
    difference = abs(left.ee_pose.z - right.ee_pose.z)
result = {"sample": sample, "height_difference_m": difference}
