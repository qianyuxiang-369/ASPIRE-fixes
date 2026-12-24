"""One isolated G1-swap episode. No external robot URL or task oracle for policies."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

import httpx

ROOT = Path(__file__).resolve().parents[1]


def feedback(previous):
    """Only prior code and SDK receipts. No simulator state or evaluation data."""
    if not (previous / "score.json").is_file():
        raise ValueError(f"Expected a completed episode in {previous}")
    (events,) = (previous / "run").glob("*/events.jsonl")
    programs = [
        e
        for e in map(json.loads, events.read_text().splitlines())
        if e["tool"] == "cap_run_program"
    ]
    if len(programs) != 1:
        raise ValueError("Expected one complete policy in the previous episode")
    event = programs[0]
    return (
        "\n上一轮已结束，场景已重置。根据上轮程序和 SDK 回执独立改进，提交一份完整程序。\n"
        + event["args"]["code"]
        + "\nSDK 回执 "
        + json.dumps(event["calls"], ensure_ascii=False)
        + "\n错误 "
        + str(event["error"])
    )


def replay(client, addr, policy, out):
    code = policy.read_bytes()
    (out / "policy.py").write_bytes(code)
    response = client.post(
        addr + "/mcp/",
        headers={"accept": "application/json, text/event-stream"},
        json=dict(
            jsonrpc="2.0",
            id=1,
            method="tools/call",
            params=dict(name="cap_run_program", arguments={"code": code.decode()}),
        ),
    )
    reply = response.raise_for_status().json()
    (out / "reply.json").write_text(json.dumps(reply, ensure_ascii=False))
    return dict(
        mode="replay",
        sha256=hashlib.sha256(code).hexdigest(),
        program_ok=not reply["result"]["isError"],
    )


def run_agent(port, prompt, out):
    (out / "prompt.txt").write_text(prompt)
    env = dict(os.environ, ASPIRE_PYROBOT_PORT=port, ASPIRE_PYROBOT_PROVIDER="codex")
    with (out / "agent.log").open("x") as err, (out / "answer.md").open("x") as answer:
        subprocess.run(
            [ROOT / "scripts/start_pyrobot_agent.sh", "exec", "--approve-program", prompt],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=answer,
            stderr=err,
            check=True,
            timeout=900,
        )
    return dict(mode="agent")


def run_client(url, args, prompt):
    out = args.out
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    addr = f"http://127.0.0.1:{port}"
    # Verify MuJoCo before opening a session. Never opt into station truth.
    cmd = [
        ROOT / ".venv-pyrobot/bin/python",
        "-I",
        "-B",
        "-m",
        "cap_harness.pyrobot.server",
        "--backend-url",
        url,
        "--port",
        port,
        "--expected-model",
        "agibot_g1",
        "--g1-mujoco",
        "--allow-motion",
        "--log-dir",
        out / "run",
        "--timeout-s",
        "60",
    ]
    with (
        (out / "server.log").open("x") as log,
        subprocess.Popen(cmd, stdout=log, stderr=log) as proc,
        httpx.Client(trust_env=False, timeout=240) as client,
    ):
        try:
            deadline = time.monotonic() + 90
            while True:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Check {log.name}")
                try:
                    health = client.get(addr + "/health").raise_for_status().json()
                    if Path(health["log_dir"]).parent.resolve() != (out / "run").resolve():
                        raise RuntimeError("The MCP port belongs to a different episode")
                    break
                except httpx.ConnectError:
                    time.sleep(0.1)
            started = time.monotonic()
            if args.policy:
                info = replay(client, addr, args.policy, out)
            else:
                info = run_agent(port, prompt, out)
            info["wall_s"] = time.monotonic() - started
            (out / "execution.json").write_text(json.dumps(info))
        finally:
            if proc.poll() is None:
                proc.terminate()


async def main():
    from evaluate_swap import TASKS, episode

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt", type=Path)
    mode.add_argument("--policy", type=Path)
    parser.add_argument(
        "--previous", type=Path, help="Include a prior single attempt with --prompt"
    )
    parser.add_argument("--solver-port", type=int, default=18093)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--ready", action="store_true", help="Start above red can via SDK")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    if args.previous and not args.prompt:
        parser.error("--previous requires --prompt")
    prompt = args.prompt.read_text() if args.prompt else None
    if args.previous:
        prompt += feedback(args.previous)
    args.out.mkdir(parents=True, exist_ok=False)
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
            lambda url: run_client(url, args, prompt),
            record=sample,
            ready=args.ready,
        )
    score["ready"] = args.ready
    (args.out / "score.json").write_text(json.dumps(score, indent=2))
    print(json.dumps(score), flush=True)
    if args.video:
        from pyrobot_g1_video import encode
        from swap_sim import SwapSimulation

        await encode(SwapSimulation(), states, args.out, ["overview"], 15)


if __name__ == "__main__":
    asyncio.run(main())
