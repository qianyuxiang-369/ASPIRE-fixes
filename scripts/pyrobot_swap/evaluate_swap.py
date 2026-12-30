"""Host-only evaluator. No task state is exposed through the robot API."""

import argparse
import asyncio
import json
import math
from pathlib import Path
import tempfile

from aiohttp.test_utils import TestServer
import numpy as np
from pyrobot_sdk import Robot

from .scenes import GOAL_TOLERANCE_M, NAMES, Scene
from .serve import application
from .tool import HAND

TASKS = ("lift", "transfer", "swap")


class Evaluation:
    def __init__(self, robot, task, record=None, events=None):
        m = robot.model
        self.record = record
        self.events = events
        self.task = task
        self.start = {n: m.body(n).pos.copy() for n in NAMES}
        self.goal = dict(self.start)
        if task == "swap":
            self.goal.update(red=self.start["black"], black=self.start["red"])
        elif task == "transfer":
            # The transfer destination follows the cabinet, not an offset source can.
            self.goal["red"] = robot.red_origin + [0, 0.12, 0]
        elif task != "lift":
            raise ValueError(task)
        self.height = dict.fromkeys(NAMES, 0.0)
        self.lifts = []
        self.raised = set()
        self.top = m.geom("top").id
        self.cans = {m.geom(n + "_contact").id: n for n in NAMES}
        self.body_names = [m.body(i).name for i in m.geom_bodyid]
        self.support = set()
        self.max_slip = 0.0

    def observe(self, robot):
        d = robot.data
        self.support.clear()
        self.touching = False
        contacts = {n: set() for n in NAMES}
        links = {n: set() for n in NAMES} if self.events is not None else None
        for c in d.contact:
            a, b = c.geom
            if b in self.cans:
                a, b = b, a
            if a not in self.cans or c.efc_address < 0 or d.efc_force[c.efc_address] <= 0:
                continue
            name = self.cans[a]
            if links is not None and robot.model.geom_contype[b] == 2:
                links[name].add(self.body_names[b])
            if b == self.top:
                self.support.add(name)
            elif self.body_names[b].startswith(("thumb", "finger")):
                self.touching = True
                contacts[name].add(self.body_names[b] == "thumb")
            elif self.body_names[b] == HAND["link"]:
                self.touching = True
        for n in NAMES:
            body = d.body(n)
            dz = float(body.xpos[2] - self.start[n][2])
            if n in self.support:
                self.raised.discard(n)
            if len(contacts[n]) == 2 and n not in self.support:
                self.height[n] = max(self.height[n], dz)
                palm = d.body(HAND["link"])
                center = palm.xpos + palm.xmat.reshape(3, 3) @ HAND["palm_center_m"]
                self.max_slip = max(self.max_slip, math.dist(center, body.xpos))
                if dz >= 0.12 and n not in self.raised:
                    self.lifts.append(n)
                    self.raised.add(n)
            if self.events is not None:
                self.events.observe(
                    robot,
                    n,
                    self.goal[n],
                    tolerance=GOAL_TOLERANCE_M,
                    supported=n in self.support,
                    links=links[n],
                    opposed=len(contacts[n]) == 2,
                    raised=n in self.raised,
                )

        if self.record is not None:
            self.record(robot)

    def finish(self, robot):
        d = robot.data
        q = d.qpos[: robot.robot_size].copy()
        stable = True
        clear = True
        for _ in range(round(1 / robot.model.opt.timestep)):
            robot.step(q)
            clear = clear and not self.touching
            errors = {n: math.dist(d.body(n).xpos, self.goal[n]) for n in NAMES}
            for n, e in errors.items():
                body = d.body(n)
                if (
                    n not in self.support
                    or e > GOAL_TOLERANCE_M
                    or body.xmat[8] < math.cos(math.radians(5))
                    or np.linalg.norm(body.cvel) > 0.03
                ):
                    stable = False
        released = clear and bool(np.max(abs(q[robot.fingers])) < 1e-5)
        lifted = all(n in self.lifts for n in (NAMES if self.task == "swap" else ("red",)))
        return dict(
            task=self.task,
            success=stable and released and lifted,
            stable=stable,
            released=released,
            errors_m=errors,
            peak_lifts_m=self.height,
            lifts=self.lifts,
            max_slip_m=self.max_slip,
        )


async def episode(
    directory, solver_port, task, execute, *, robot=None, record=None, ready=False, events=None
):
    """A fresh local server for one trial. Only its URL is given to the client."""
    if robot is None:
        robot = Scene()
    app = application(directory, solver_port, robot)
    robot.configure(app)
    async with TestServer(app, host="127.0.0.1") as server:
        url = str(server.make_url("")).rstrip("/")
        if ready:
            from .sdk_example import prepare

            def setup():
                with Robot(url) as client:
                    prepare(client)

            await asyncio.to_thread(setup)
        score = Evaluation(robot, task, record, events)
        robot.on_step = score.observe
        if record is not None:
            record(robot)
        await asyncio.to_thread(execute, url)
    return score.finish(robot)


if __name__ == "__main__":
    from .sdk_example import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="swap")
    parser.add_argument("--solver-port", type=int, default=18093)
    args = parser.parse_args()

    def execute(url):
        with Robot(url) as client:
            run(client, args.task)

    with tempfile.TemporaryDirectory() as tmp:
        report = asyncio.run(episode(Path(tmp), args.solver_port, args.task, execute))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["success"] else 1)
