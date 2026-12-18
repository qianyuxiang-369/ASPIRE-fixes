"""Fixed S2 assembly from live RGB-D, encoder and wrist measurements."""


def multiply(a, b):
    w, x, y, z = a
    r, i, j, k = b
    return [
        w * r - x * i - y * j - z * k,
        w * i + x * r + y * k - z * j,
        w * j - x * k + y * r + z * i,
        w * k + x * j - y * i + z * r,
    ]


def invert_pose(pose):
    q = pose.quaternion_wxyz
    q_inv = [q[0], -q[1], -q[2], -q[3]]
    v = multiply(multiply(q_inv, [0, *pose.position]), q)
    return Pose(
        position=[-v[1], -v[2], -v[3]],
        quaternion_wxyz=q_inv,
        frame=pose.frame,
    )


def payload(tip, relative):
    q = tip.quaternion_wxyz
    v = multiply(multiply(q, [0, *relative.position]), [q[0], -q[1], -q[2], -q[3]])
    return Pose(
        position=[tip.position[i] + v[i + 1] for i in range(3)],
        quaternion_wxyz=multiply(q, relative.quaternion_wxyz),
        frame="base_link",
    )


def fail(stage, reason):
    return {"ok": False, "stage": stage, "reason": reason}


def move(plan, stage, attachment=None):
    target = plan["targets"][stage]
    part = None
    if attachment is not None:
        part = payload(get_robot_state().end_effector_poses["primary"], attachment)
    if stage == "pregrasp" and plan.get("pregrasp_seed") is not None:
        reply = tabletop_s2.transit_10dof(
            target, pregrasp_seed=plan["pregrasp_seed"], max_steps=280
        )
    elif stage in ("pregrasp", "transfer"):
        reply = tabletop_s2.transit_10dof(target, payload_pose=part, max_steps=280)
    else:
        reply = tabletop_s2.move_line_10dof(
            target, payload_pose=part, check_clearance=stage not in ("grasp", "breakaway")
        )
    if not reply.ok:
        return fail(stage, str(reply.error))
    return {"ok": True}


def pick(plan):
    attachment = plan["tcp_from_disk"]
    for stage in ("pregrasp", "hover", "grasp"):
        reply = move(plan, stage)
        if not reply["ok"]:
            return reply
        if stage == "hover":
            empty = tabletop_s2.verify_grasp()
            if not empty["ok"] or empty["jaw_stroke_mm"] > 1:
                return fail("tare", "expected empty open gripper")
    if not close_gripper().ok:
        return fail("close", "gripper failed")
    grip = tabletop_s2.verify_grasp()
    if not grip["ok"] or not grip["stroke_ok"]:
        return fail("close", grip)
    best_hand = None
    for stage in ("breakaway", "lift"):
        reply = move(plan, stage, attachment)
        if not reply["ok"]:
            return reply
        weight = tabletop_s2.verify_grasp(tare_force_N=empty["force_world_N"])
        if not weight["ok"] or not weight["held"]:
            return fail(stage, weight)
        hand = tabletop_s2.estimate_in_hand_pose(attachment)
        if hand["ok"]:
            best_hand = hand
            attachment = hand["tcp_from_part"]
    return best_hand if best_hand is not None else {"ok": True, "tcp_from_part": attachment}


def place(plan, fixture, face):
    if not plan["ok"]:
        return fail(fixture + "_plan", plan)
    attachment = plan["tcp_from_disk"]
    for stage in ("transfer", "above_pins"):
        reply = move(plan, stage, attachment)
        if not reply["ok"]:
            return reply
    alignment = tabletop_s2.visual_servo_align(
        face,
        attachment,
        fixture=fixture,
        max_iters=12 if fixture == "rotary" else 10,
        tol_mm=0.30 if fixture == "rotary" else 0.75,
        clock_tol_deg=0.45 if fixture == "rotary" else 1.2,
        tilt_tol_deg=1.5,
    )
    if alignment["ok"] and alignment["converged"]:
        face = alignment["fixture_pose"]
        attachment = alignment["tcp_from_part"]
    elif not (
        fixture == "spindle"
        and alignment.get("reason") == "paired_depth_unresolved"
        and alignment.get("iterations") == 1
    ):
        return fail(fixture + "_alignment", alignment)
    if fixture == "rotary":
        contact = tabletop_s2.force_guided_rotary_seat(face, attachment)
    else:
        contact = tabletop_s2.force_guided_spindle_insert(face, attachment)
    if not contact["ok"] or not contact["released"]:
        return fail(fixture + "_contact", contact)
    evidence = tabletop_s2.verify_seating(face, fixture=fixture)
    if fixture == "spindle" and evidence.get("reason") in (
        "casting_not_found_on_fixture",
        "conflicting_views",
    ):
        # Move the empty jaws back along the surveyed approach. A missing
        # view never authorizes another insertion or another gripper close.
        look = tabletop_s2.move_line_10dof(plan["targets"]["transfer"], check_clearance=True)
        if not look.ok:
            return fail("spindle_view", str(look.error))
        evidence = tabletop_s2.verify_seating(face, fixture=fixture)
    if not evidence["ok"] or not evidence["seated"]:
        return fail(fixture + "_verification", evidence)
    return {"ok": True, "face": face, "part": evidence["part_pose"], "branch": evidence["branch"]}


def desk_release(mid, held):
    target = payload(mid["targets"]["seat"], mid["tcp_from_disk"])
    reply = move(mid, "transfer", held["tcp_from_part"])
    if not reply["ok"]:
        return reply
    # Level the measured post-lift casting orientation before entering contact descent.
    above_part = Pose(
        position=[target.position[0], target.position[1], target.position[2] + 0.018],
        quaternion_wxyz=list(target.quaternion_wxyz),
        frame="base_link",
    )
    leveled_above = payload(above_part, invert_pose(held["tcp_from_part"]))
    part_now = payload(get_robot_state().end_effector_poses["primary"], held["tcp_from_part"])
    reply_lv = tabletop_s2.move_line_10dof(leveled_above, payload_pose=part_now, check_clearance=True)
    if not reply_lv.ok:
        reply = move(mid, "above_pins", held["tcp_from_part"])
        if not reply["ok"]:
            return reply
    released = tabletop_s2.place_on_desk(target, held["tcp_from_part"])
    if not released["ok"] or not released["released"]:
        return fail("desk_release", released)
    disk = tabletop_s2.estimate_casting_pose(desk_prior=target)
    if not disk["ok"] or not disk["refined"]:
        # The open jaws can still obscure the rim at the withdrawal height.
        look = tabletop_s2.move_line_10dof(mid["targets"]["transfer"], check_clearance=True)
        if not look.ok:
            return fail("desk_view", str(look.error))
        disk = tabletop_s2.estimate_casting_pose(desk_prior=target)
        if not disk["ok"] or not disk["refined"]:
            disk = tabletop_s2.estimate_casting_pose()
        if not disk["ok"] or not disk["refined"]:
            return fail("desk_relocalization", disk)
    if sum((disk["pose"].position[k] - target.position[k]) ** 2 for k in range(3)) > 0.015**2:
        return fail("desk_relocalization", "inconsistent desk position")
    return disk


def assemble():
    disk = tabletop_s2.estimate_casting_pose()
    if not disk["ok"] or not disk["refined"]:
        return fail("casting", disk)
    rotary = tabletop_s2.estimate_fixture_pose("rotary", table_z_m=disk["table_z_m"])
    spindle = tabletop_s2.estimate_fixture_pose("spindle", table_z_m=disk["table_z_m"])
    if not rotary["ok"] or not spindle["ok"]:
        return fail("fixtures", [rotary, spindle])
    r, s = rotary["pose"], spindle["pose"]
    choices = tabletop_s2.compute_grasp_candidates(
        disk["pose"], table_z_m=disk["table_z_m"], rotary_pose=r, spindle_pose=s, max_candidates=1
    )
    if choices.get("reason") == "no_feasible_grasp_candidates":
        turn = tabletop_s2.plan_desk_turn(disk["pose"], r, s)
        if not turn["ok"]:
            return fail("desk_plan", turn)
        held = pick(turn["first"])
        if not held["ok"]:
            return held
        disk = desk_release(turn["placement"], held)
        if not disk["ok"]:
            return disk
        choices = tabletop_s2.compute_grasp_candidates(
            disk["pose"],
            table_z_m=disk["table_z_m"],
            rotary_pose=r,
            spindle_pose=s,
            max_candidates=1,
            preferred_grasp=[turn["next_feed_deg"], turn["next_tilt_deg"]],
        )
    if not choices["ok"]:
        return fail("candidates", choices)
    # Each candidate already contains its checked slide. Reuse exactly this path.
    first = pick(choices["best"])
    if not first["ok"]:
        return first
    plan = tabletop_s2.plan_rotary_placement(
        first["tcp_from_part"], r, spindle_pose=s, desk_pose=disk["pose"]
    )
    seated = place(plan, "rotary", r)
    if not seated["ok"]:
        return seated
    regrasp = tabletop_s2.plan_rotary_regrasp(
        seated["face"], s, part_pose=seated["part"], branch=seated["branch"], desk_pose=disk["pose"]
    )
    if not regrasp["ok"]:
        return fail("regrasp_plan", regrasp)
    second = pick(regrasp)
    if not second["ok"]:
        return second
    if regrasp.get("desk_switch"):
        switch = regrasp["desk_switch"]
        staged = desk_release(switch["placement"], second)
        if not staged["ok"]:
            return staged
        hint = switch["second"]
        fresh = tabletop_s2.compute_grasp_candidates(
            staged["pose"],
            table_z_m=staged["table_z_m"],
            spindle_pose=s,
            preferred_grasp=[hint["feed_deg"], hint["tilt_deg"]],
            max_candidates=1,
        )
        if not fresh["ok"]:
            return fail("switch_plan", fresh)
        second = pick(fresh["best"])
        if not second["ok"]:
            return second
    insertion = tabletop_s2.plan_spindle_insertion(
        second["tcp_from_part"], s, branch=regrasp["spindle_branch"]
    )
    return place(insertion, "spindle", s)


result = assemble()
print(result)
