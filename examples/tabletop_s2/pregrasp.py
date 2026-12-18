"""S2 Dev pregrasp check. Stop above the casting with the jaws open."""

import math


def locate_disk():
    for query in ("silver metal disk", "silver circular casting lying flat on the tabletop"):
        loc = localize_object(query, camera_name="s2_head_rgbd", target_frame="base_link")
        if loc.ok and len(loc.point_cloud.points) >= 100:
            return loc
    return None


def approach(loc):
    # A round PCA box does not define a physical grasp heading. Use the
    # approach direction from the Dev pick experiment, in the S2 tool frame.
    center = loc.geometry.pose.position
    yaw = math.atan2(float(center[1]), float(center[0])) + math.radians(60)
    c, s = math.cos(yaw), math.sin(yaw)
    points = loc.point_cloud.points

    def midpoint(dx, dy):
        samples = sorted(float(p[0]) * dx + float(p[1]) * dy for p in points)
        edge = len(samples) // 100
        return 0.5 * (samples[edge] + samples[-1 - edge])

    across = midpoint(c, s)
    # The TCP sits behind the disk center along the gripper feed direction.
    forward = midpoint(s, -c) - 0.017
    x, y = across * c + forward * s, across * s - forward * c

    def target(dz):
        return {
            "frame": "base_link",
            "position": [x, y, float(center[2]) + dz],
            "rpy_deg": [94.0, 0.0, math.degrees(yaw)],
        }

    transit = tabletop_s2.transit_10dof(target(0.240), max_steps=240)
    if not transit.ok:
        return {"ok": False, "stage": "pregrasp_failed"}
    hover = tabletop_s2.move_line_10dof(target(0.042), max_steps=120, check_clearance=True)
    return {"ok": hover.ok, "stage": "pregrasp_reached" if hover.ok else "pregrasp_failed"}


disk = locate_disk()
if disk is None:
    result = {"ok": False, "stage": "localize_failed"}
elif not open_gripper().ok:
    result = {"ok": False, "stage": "grasp_failed"}
else:
    result = approach(disk)
