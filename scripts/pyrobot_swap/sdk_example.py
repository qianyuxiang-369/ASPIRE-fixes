"""Fixed-layout reference policy, only for the simulated G1-swap fixture."""

import math

from pyrobot_sdk import Pose6D

# Measured base_link coordinates and two approach waypoints for the bundled layout.
RED = (0.6765, 0.07, 0.3595)
BLACK = (0.6765, -0.07, 0.3595)
BUFFER = (RED[0], RED[1] + 0.12, RED[2])
APPROACH = (
    Pose6D(0.344563, 0.735381, 0.448458, 0.789468, 0.159871, 0.412428, -0.425542),
    Pose6D(0.605827, 0.509410, 0.633237, 0.642426, -0.096825, 0.702212, -0.291226),
)


def grasp_frame(point):
    # Local X up. Offset from Link_hand_l to the center of the fingers.
    yaw = 0.67
    s, c = math.sin(yaw), math.cos(yaw)
    a, b = math.cos(yaw / 2) / math.sqrt(2), math.sin(yaw / 2) / math.sqrt(2)
    x, y, z = point
    return Pose6D(x + 0.05 * s - 0.102 * c, y + 0.05 * c + 0.102 * s, z, a, -b, a, b)


def checked(result):
    if not result.success:
        raise RuntimeError(result.error)
    return result.data


def above(point):
    x, y, z = point
    return (x, y, z + 0.155)


def prepare(robot):
    for pose in APPROACH:
        checked(robot.move_to_pose(pose, 1.2, "left"))
    checked(robot.move_to_pose(grasp_frame(above(RED)), 1.2, "left"))


def run(robot, task="swap"):
    home = checked(robot.get_state("left")).ee_pose
    prepare(robot)
    current = above(RED)

    def move(pose, seconds):
        checked(robot.move_to_pose(pose, seconds, "left"))

    def line(target):
        nonlocal current
        if current == target:
            return
        # Short Cartesian segments limit drift during joint interpolation.
        for i in range(1, 5):
            point = [x + (y - x) * i / 4 for x, y in zip(current, target)]
            move(grasp_frame(point), 0.44)
        current = target

    trips = [(RED, RED if task == "lift" else BUFFER)]
    if task == "swap":
        trips.extend([(BLACK, RED), (BUFFER, BLACK)])
    for source, destination in trips:
        line(above(source))
        line(source)
        checked(robot.set_gripper("close", "left", 0.3))
        line(above(source))
        line(above(destination))
        line(destination)
        checked(robot.set_gripper("open", "left", 0.3))
        line(above(destination))
    line(above(RED))
    for pose in reversed(APPROACH):
        move(pose, 1.2)
    move(home, 1.2)
