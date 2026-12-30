"""Single G1-swap trial. Always construct an isolated simulation, never accept a URL."""

import argparse
import asyncio
from contextlib import AsyncExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from aiohttp.test_utils import TestServer
import numpy as np
from pyrobot_experiment import experiment_args, programs, run_client, save_execution
from pyrobot_g1_video import encode
from pyrobot_swap.evaluate_swap import TASKS, episode
from pyrobot_swap.events import Events
from pyrobot_swap.scenes import BLIND, GOAL_TOLERANCE_M, VISION, Scene, localization
from pyrobot_swap.swap_sim import FOLDER, SCENE

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments/pyrobot"


class Recorder:
    trajectory_hz = 50

    def __init__(self, robot, stream, events=None):
        self.events = events
        self.stream = stream
        self.last = -1
        m = robot.model
        self.cabinet = m.geom_bodyid == m.body("cabinet").id
        self.robot = m.geom_contype == 2
        self.right = [m.joint(j).qposadr[0] for j in robot.groups["right"]["joints"]]
        self.initial = robot.data.qpos[self.right]
        self.black = robot.data.body("black").xpos.copy()
        self.right_delta = self.black_delta = 0.0
        self.collision = False

    def __call__(self, robot):
        d = robot.data
        if self.events is not None:
            if self.last < 0:
                self.events.origin = d.time
            self.events.record_step(robot)
        if d.time - self.last >= 1 / self.trajectory_hz - 1e-9:
            self.last = d.time
            self.stream.write(json.dumps(dict(sim=d.time, qpos=d.qpos.tolist())) + "\n")
        self.right_delta = max(
            self.right_delta, float(np.max(abs(d.qpos[self.right] - self.initial)))
        )
        self.black_delta = max(
            self.black_delta, float(np.linalg.norm(d.body("black").xpos - self.black))
        )
        for c in d.contact:
            a, b = c.geom
            if (self.robot[a] and self.cabinet[b]) or (self.robot[b] and self.cabinet[a]):
                self.collision = True
                if self.events is not None:
                    m = robot.model
                    link, obstacle = (a, b) if self.robot[a] else (b, a)
                    self.events.emit(
                        robot,
                        m.body(m.geom_bodyid[obstacle]).name,
                        "collision",
                        link=m.body(m.geom_bodyid[link]).name,
                    )


def local_solver(profile, settings, info):
    from kinematic_solver.service import build_service, create_app

    service = build_service(
        profile_path=FOLDER / "profile.json",
        urdf_path=FOLDER / "model.urdf",
        tcp_links=profile["ee_links"],
        base_frame="base_link",
        **settings,
    )
    app = create_app(service)
    info["ik"] = []
    info["ik_tolerance"] = service.info()["tolerance"]

    async def record_ik(request, response):
        # Keep the solver's own diagnostics out of the running policy and the SDK.
        if request.path == "/api/v1/ik" and response.status in (200, 422):
            body = await request.json()
            reply = json.loads(response.body)
            info["ik"].append(
                dict(
                    side=body["side"],
                    target=body["target"],
                    joints=body["joints"],
                    diagnostics=reply.get("diagnostics"),
                    error=reply.get("error"),
                )
            )

    app.on_response_prepare.append(record_ik)
    return TestServer(app, host="127.0.0.1"), service


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(g1_mujoco=True, expected_model="agibot_g1", allow_motion=True)
    solver = parser.add_mutually_exclusive_group()
    solver.add_argument("--solver-port", type=int, default=18093)
    solver.add_argument("--seed", type=int, help="Use the benchmark condition and a local solver")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--task", required=True, choices=(*TASKS, "locate"))
    parser.add_argument("--variant", choices=(*VISION, *BLIND), default="full")
    parser.add_argument("--layout-yaw-deg", type=float, default=0.0)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--ready", action="store_true", help="Start above red can via SDK")
    parser.add_argument("--video", action="store_true")
    parser.add_argument(
        "--strict-score", action="store_true", help="Apply benchmark checks to unseeded trials"
    )
    args, prompt = experiment_args(parser)
    locate = args.task == "locate"
    if locate and args.ready:
        parser.error("A read-only localization trial cannot use --ready")
    args.allow_motion = not locate
    robot = Scene(args.variant, seed=args.seed, layout_yaw_deg=args.layout_yaw_deg)
    robot.max_steps = args.max_steps
    events = Events(robot) if os.getenv("ASPIRE_PYROBOT_FEEDBACK") == "1" and not locate else None
    info = {}

    def execute(url):
        try:
            info.update(run_client(url, args, prompt))
        except subprocess.TimeoutExpired as exc:
            if args.policy:
                raise
            info.update(
                mode="agent",
                provider=args.provider,
                model=args.model,
                agent_exit=124,
                timeout=True,
                wall_s=exc.timeout,
                g1_mujoco=True,
                motion_enabled=args.allow_motion,
            )

    states = args.out / "states.jsonl"
    async with AsyncExitStack() as stack:
        if args.seed is not None:
            settings = dict(backend_name="simple", iterations=100, damping=0.0002)
            server, service = local_solver(robot.profile, settings, info)
            solver = await stack.enter_async_context(server)
            args.solver_port = solver.port
            info.update(
                solver=settings,
                condition=robot.condition,
                timestep=robot.model.opt.timestep,
                camera=robot.calibration["head"]["intrinsics"],
            )
        with tempfile.TemporaryDirectory() as tmp, states.open("x") as stream:
            record = Recorder(robot, stream, events)
            score = await episode(
                Path(tmp),
                args.solver_port,
                "lift" if locate else args.task,
                execute,
                robot=robot,
                record=record,
                ready=args.ready,
                events=events,
            )
    if args.seed is not None:
        sys.path.insert(0, str(EXPERIMENTS))
        if robot.motion_steps:
            from clearance import first_self_contact

            score["self_contact"] = first_self_contact(
                SCENE.parent, service.model.arm_joints, robot.model, states
            )
        if events is not None:
            # Only after the policy and the HTTP servers are closed. Never retry motion.
            for request in info["ik"]:
                if request["error"] and request["error"]["code"] == "unreachable":
                    from preflight import explain_rejection

                    request["diagnosis"] = explain_rejection(
                        service, request["side"], request["joints"], request["target"]
                    )
                    break
        info.update(
            motion_steps=robot.motion_steps,
            truncated=robot.truncated,
            trajectory_hz=record.trajectory_hz,
        )
    (run,) = (args.out / "run").iterdir()
    if info.get("timeout"):
        info["robot_model"] = json.loads((run / "session.json").read_text())["capabilities"][
            "robot_model"
        ]
    if (
        args.strict_score
        or args.seed is not None
        or args.max_steps is not None
        or locate
        or args.variant != "full"
    ):
        submitted = programs(run)
        if events is not None:
            info["events"] = events.report(submitted)
            if len(submitted) == 1:
                info["call_intervals_s"] = events.intervals(submitted[0].get("activity", []))
        if locate:
            score = localization(robot, submitted)
        score.update(
            variant=args.variant,
            physical=score["success"],
            collision=record.collision,
            right_delta_rad=record.right_delta,
            black_delta_m=record.black_delta,
            executions=sum(bool(e["calls"]) for e in submitted),
        )
        score["success"] = (
            not info.get("timeout")
            and not robot.truncated
            and score["physical"]
            and not record.collision
            and record.right_delta < 1e-5
            and (args.task == "swap" or record.black_delta <= GOAL_TOLERANCE_M)
            and (args.online or score["executions"] == 1)
        )
    else:
        score["ready"] = args.ready
    if args.video:
        await encode(robot, states, args.out, ["overview"], 15)
    save_execution(args.out, info, score)
    print(json.dumps(score), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
