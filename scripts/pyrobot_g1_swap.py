"""Run a G1-swap episode on a fresh local MuJoCo backend."""

import argparse
import asyncio
import json
from pathlib import Path
import tempfile

from pyrobot_experiment import experiment_args, run_client, save_execution


async def main():
    from pyrobot_swap.evaluate_swap import TASKS, episode

    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(g1_mujoco=True, allow_motion=True, expected_model="agibot_g1")
    parser.add_argument("--solver-port", type=int, default=18093)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--ready", action="store_true", help="Start above red can via SDK")
    parser.add_argument("--video", action="store_true")
    args, prompt = experiment_args(parser)
    info = {}

    def execute(url):
        info.update(run_client(url, args, prompt))

    states = args.out / "states.jsonl"
    with tempfile.TemporaryDirectory() as tmp, states.open("x") as stream:
        last = -1.0

        def sample(robot):
            nonlocal last
            if robot.data.time - last >= 1 / 50 - 1e-9:
                last = robot.data.time
                stream.write(json.dumps(dict(sim=last, qpos=robot.data.qpos.tolist())) + "\n")

        score = await episode(
            Path(tmp),
            args.solver_port,
            args.task,
            execute,
            record=sample,
            ready=args.ready,
        )
    score["ready"] = args.ready
    save_execution(args.out, info, score)
    print(json.dumps(score), flush=True)
    if args.video:
        from pyrobot_g1_video import encode
        from pyrobot_swap.swap_sim import SwapSimulation

        await encode(SwapSimulation(), states, args.out, ["overview"], 15)


if __name__ == "__main__":
    asyncio.run(main())
