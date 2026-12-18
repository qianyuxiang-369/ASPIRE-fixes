"""Preview the grasp and transfer, then attempt a force-guarded rotary release."""

import math


def multiply(a, b):
    w, x, y, z = a
    r, i, j, k = b
    return [
        w * r - x * i - y * j - z * k,
        w * i + x * r + y * k - z * j,
        w * j - x * k + y * r + z * i,
        w * k + x * j - y * i + z * r,
    ]


def payload(tip, relative):
    q = tip.quaternion_wxyz
    v = multiply(multiply(q, [0, *relative.position]), [q[0], -q[1], -q[2], -q[3]])
    return Pose(
        position=[tip.position[i] + v[i + 1] for i in range(3)],
        quaternion_wxyz=multiply(q, relative.quaternion_wxyz),
        frame="base_link",
    )


def seat_target(plan, height, angle, xy=(0.0, 0.0)):
    # Keep the disk center fixed while adjusting the clock around the pilot.
    seat = plan["targets"]["seat"]
    center = payload(seat, plan["tcp_from_disk"]).position
    x, y = seat.position[0] - center[0], seat.position[1] - center[1]
    theta = math.radians(angle)
    c, s = math.cos(theta), math.sin(theta)
    q = [math.cos(theta / 2), 0, 0, math.sin(theta / 2)]
    return Pose(
        position=[
            center[0] + c * x - s * y + xy[0],
            center[1] + s * x + c * y + xy[1],
            seat.position[2] + height,
        ],
        quaternion_wxyz=multiply(q, seat.quaternion_wxyz),
        frame="base_link",
    )


def probe(plan, target):
    tip = get_robot_state().end_effector_poses["primary"]
    return tabletop_s2.move_line_10dof(
        target,
        payload_pose=payload(tip, plan["tcp_from_disk"]),
        max_steps=36,
        check_clearance=False,
    )


def wrist_force(tip):
    # The transducer reports the force exerted by the wrist on the tool.
    # Transform each sample before differencing so a clock adjustment does
    # not look like a lateral contact. The mounting rotation is fixed on S2.
    mount = [0.99991143606, 0.010396910533, 0.0082932822198, 0.00049573080707]
    half = math.sqrt(0.5)
    sensor = multiply([half, 0, 0, half], mount)
    q = multiply(tip.quaternion_wxyz, [sensor[0], -sensor[1], -sensor[2], -sensor[3]])
    force = tabletop_s2.get_wrist_wrench()["force_N"]
    rotated = multiply(multiply(q, [0, *force]), [q[0], -q[1], -q[2], -q[3]])
    return [float(component) for component in rotated[1:]]


def guide_offset(xy, force, tried):
    # Follow the contact reaction if it is resolved above the sensor noise.
    # Also cover the cardinal directions when friction masks the reaction.
    norm = math.hypot(force[0], force[1])
    options = []
    if norm > 0.6:
        step = 0.002 if len(tried) < 3 else 0.001
        options.append((xy[0] - step * force[0] / norm, xy[1] - step * force[1] / norm))
    for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        options.append((0.002 * x, 0.002 * y))
    for x, y in options:
        if math.hypot(x, y) <= 0.004 and all(math.hypot(x - u, y - v) > 0.0007 for u, v in tried):
            return (x, y)
    return None


def retract_held(plan, goal):
    if not probe(plan, goal).ok:
        return False
    state = get_robot_state()
    tip = state.end_effector_poses["primary"]
    return (
        0.04 < state.gripper_positions["primary"] < 0.85
        and abs(float(tip.position[2] - goal.position[2])) <= 0.001
    )


def try_release(plan):
    state = get_robot_state()
    if not 0.04 < state.gripper_positions["primary"] < 0.85:
        return {"ok": False, "stage": "grasp_failed", "at": "above_pins"}
    baseline = wrist_force(state.end_effector_poses["primary"])
    if not all(math.isfinite(f) for f in baseline):
        return {"ok": False, "stage": "rotary_failed", "at": "wrist_baseline"}
    # Empirical residual for the 17 mm setback and 94 degree approach.
    # Express the correction along the jaw and feed axes, not in table coordinates.
    bearing = math.radians(plan["yaw_deg"] + plan["turn_deg"])
    c, s = math.cos(bearing), math.sin(bearing)
    xy = (0.0015 * c + 0.001 * s, 0.0015 * s - 0.001 * c)
    tried = [xy]
    angles = (-0.5, 0.5, -1.5, 1.5, -2.5)
    clock = 0
    entry = (0.024, 0.021, 0.020, 0.019, 0.018, 0.017, 0.016)
    approach = entry
    while True:
        angle = angles[clock]
        for height in approach + (0.015, 0.013, 0.012, 0.011, 0.010, 0.009, 0.0074, 0.0057, 0.0038):
            goal = seat_target(plan, height, angle, xy)
            reply = probe(plan, goal)
            if not reply.ok:
                return {
                    "ok": False,
                    "stage": "rotary_failed",
                    "at": "probe",
                    "error": str(reply.error),
                }
            state = get_robot_state()
            if not 0.04 < state.gripper_positions["primary"] < 0.85:
                return {"ok": False, "stage": "grasp_failed", "at": "probe"}
            measured = state.end_effector_poses["primary"]
            force = [f - b for f, b in zip(wrist_force(measured), baseline)]
            load = math.sqrt(sum(f * f for f in force))
            error = abs(float(measured.position[2] - goal.position[2]))
            print("probe", xy, angle, height, load, error, force)
            if not (load <= 4.5 and error <= 0.001):
                break
            if height == 0.0038 and load <= 3.5:
                if not open_gripper().ok or get_robot_state().gripper_positions["primary"] < 0.95:
                    return {"ok": False, "stage": "rotary_failed", "at": "release"}
                return {
                    "ok": True,
                    "stage": "released",
                    "branch": plan["branch"],
                    "offset_deg": angle,
                    "offset_xy_m": xy,
                }
        if not math.isfinite(load) or not math.isfinite(error) or height >= 0.024:
            break
        if height >= 0.015:
            offset = guide_offset(xy, force, tried)
            if offset is None or len(tried) >= 6 or clock:
                break
            # Withdraw above the center guide at the old XY before translating.
            if not retract_held(plan, seat_target(plan, 0.024, angle, xy)):
                return {"ok": False, "stage": "rotary_failed", "at": "retract"}
            xy = offset
            tried.append(xy)
            approach = entry
        else:
            if clock + 1 == len(angles):
                break
            # Keep the guide engaged, but clear the shorter eccentric pin.
            if not retract_held(plan, seat_target(plan, 0.015, angle, xy)):
                return {"ok": False, "stage": "rotary_failed", "at": "retract"}
            clock += 1
            approach = ()
    back = retract_held(plan, seat_target(plan, 0.034, angle, xy))
    return {"ok": False, "stage": "rotary_failed", "at": "no_drop", "retracted": back}


def place_on_table(plan):
    targets = plan["targets"]
    state = get_robot_state()
    if not 0.04 < state.gripper_positions["primary"] < 0.85:
        return {"ok": False, "stage": "regrasp_failed", "at": "table_approach"}
    baseline = wrist_force(state.end_effector_poses["primary"])
    if not all(math.isfinite(f) for f in baseline):
        return {"ok": False, "stage": "regrasp_failed", "at": "wrist_baseline"}
    for gap in (0.012, 0.005, 0.0):
        goal = seat_target(plan, gap, 0)
        if not probe(plan, goal).ok:
            return {"ok": False, "stage": "regrasp_failed", "at": "table_probe"}
        state = get_robot_state()
        if not 0.04 < state.gripper_positions["primary"] < 0.85:
            return {"ok": False, "stage": "regrasp_failed", "at": "table_grip"}
        tip = state.end_effector_poses["primary"]
        change = math.sqrt(sum((f - b) ** 2 for f, b in zip(wrist_force(tip), baseline)))
        if not (change <= 3.5 and abs(tip.position[2] - goal.position[2]) <= 0.001):
            back = retract_held(plan, targets["above_pins"])
            return {
                "ok": False,
                "stage": "regrasp_failed",
                "at": "table_blocked",
                "retracted": back,
            }
    if not open_gripper().ok or get_robot_state().gripper_positions["primary"] < 0.95:
        return {"ok": False, "stage": "regrasp_failed", "at": "table_release"}
    for stage in ("withdraw", "retreat"):
        reply = tabletop_s2.move_line_10dof(
            targets[stage], payload_pose=None, max_steps=120, check_clearance=stage == "retreat"
        )
        if not reply.ok:
            return {"ok": False, "stage": "regrasp_failed", "at": stage, "error": str(reply.error)}
    return {"ok": True, "stage": "table_released"}


def carry(plan):
    targets = plan["targets"]
    print("selected", plan["branch"], plan["yaw_deg"], plan["turn_deg"])
    for stage in (
        "pregrasp",
        "hover",
        "grasp",
        "breakaway",
        "lift",
        "raise",
        "transfer",
        "above_pins",
    ):
        if stage == "breakaway" and not close_gripper().ok:
            return {"ok": False, "stage": "grasp_failed"}
        part = None
        if stage in ("breakaway", "lift", "raise", "transfer", "above_pins"):
            state = get_robot_state()
            if not 0.04 < state.gripper_positions["primary"] < 0.85:
                return {"ok": False, "stage": "grasp_failed", "at": stage}
            part = payload(state.end_effector_poses["primary"], plan["tcp_from_disk"])
        if stage in ("pregrasp", "transfer"):
            reply = tabletop_s2.transit_10dof(targets[stage], payload_pose=part, max_steps=240)
        else:
            reply = tabletop_s2.move_line_10dof(
                targets[stage],
                payload_pose=part,
                max_steps=120,
                check_clearance=stage not in ("grasp", "breakaway"),
            )
        if not reply.ok:
            failure = "rotary_failed"
            if stage in ("pregrasp", "hover"):
                failure = "pregrasp_failed"
            elif stage == "grasp":
                failure = "grasp_failed"
            elif stage in ("breakaway", "lift"):
                failure = "lift_failed"
            return {"ok": False, "stage": failure, "at": stage, "error": str(reply.error)}
    if plan["branch"] == "table":
        return place_on_table(plan)
    return try_release(plan)


def transfer():
    loc = localize_object("silver metal disk", camera_name="s2_head_rgbd", target_frame="base_link")
    if not loc.ok:
        return {"ok": False, "stage": "localize_failed"}
    plan = tabletop_s2.plan_rotary_grasp(loc.point_cloud)
    if not plan["ok"]:
        return {"ok": False, "stage": "pregrasp_failed", "plan": plan}
    if "intermediate" in plan:
        placed = carry(plan["intermediate"])
        if not placed["ok"]:
            return placed
    return carry(plan)


result = transfer()
