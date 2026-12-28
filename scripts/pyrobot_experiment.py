"""Execute an Agent task or frozen policy against a PyRobot backend via ASPIRE."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time

import httpx

ROOT = Path(__file__).resolve().parents[1]


def programs(run):
    """Read the original policy and receipt together, including preflight failures."""
    events = run / "events.jsonl"
    if not events.exists():
        return []
    with events.open() as stream:
        return [event for event in map(json.loads, stream) if event["tool"] == "cap_run_program"]


def policy_status(event):
    # Keep diagnostic fields, excluding images, array handles and observation payloads.
    result = event.get("result")
    if isinstance(result, bool):
        return result
    if not isinstance(result, dict):
        return {}
    keys = {"ok", "success", "error", "reason", "stage", "failed_call", "failure_reason"}
    return {k: v for k, v in result.items() if k in keys or isinstance(v, bool)}


def feedback(previous):
    """Include only completed trials. Legacy P1 trials used score.json as completion marker."""
    report = previous / "execution.json"
    score = previous / "score.json"
    info = json.loads(report.read_text()) if report.is_file() else {}
    if info.get("agent_exit") or (not score.is_file() and "programs" not in info):
        raise ValueError(f"Expected a completed episode in {previous}")
    (run,) = (previous / "run").iterdir()
    attempts = programs(run)
    if len(attempts) != 1:
        raise ValueError("Expected one complete policy in the previous episode")
    event = attempts[0]
    outcome = dict(
        mcp_ok=event["ok"],
        calls=event["calls"],
        error=event["error"],
        backend_error=event.get("backend_error"),
        policy=policy_status(event),
    )
    if score.is_file():
        outcome["evaluation"] = json.loads(score.read_text())
    return (
        "\n上一轮已结束。请根据上轮程序和实际结果改进，提交一份独立的完整程序。"
        "上一轮数据只用于分析，当前状态需重新观测。\n"
        + event["args"]["code"]
        + "\n上一轮结果 "
        + json.dumps(outcome, ensure_ascii=False)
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


def run_agent(port, prompt, out, provider, model):
    (out / "prompt.txt").write_text(prompt)
    env = dict(
        os.environ,
        ASPIRE_PYROBOT_PORT=port,
        ASPIRE_PYROBOT_PROVIDER=provider,
        ASPIRE_PYROBOT_MODEL=model,
    )
    with (out / "agent.log").open("x") as err, (out / "answer.md").open("x") as answer:
        agent = subprocess.run(
            [ROOT / "scripts/start_pyrobot_agent.sh", "exec", "--approve-program", prompt],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=answer,
            stderr=err,
            timeout=900,
        )
    return dict(mode="agent", provider=provider, model=model, agent_exit=agent.returncode)


def run_client(url, args, prompt):
    # Keep the ephemeral port reserved until the child owns the same socket.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return _run_client(url, args, prompt, sock)


def _run_client(url, args, prompt, sock):
    out = args.out
    port = str(sock.getsockname()[1])
    addr = f"http://127.0.0.1:{port}"
    cmd = [
        ROOT / ".venv-pyrobot/bin/python",
        "-I",
        "-B",
        "-m",
        "cap_harness.pyrobot.server",
        "--backend-url",
        url,
        "--listen-fd",
        str(sock.fileno()),
        "--log-dir",
        out / "run",
        "--timeout-s",
        "60",
    ]
    if args.g1_mujoco:
        cmd.append("--g1-mujoco")
    if args.expected_model:
        cmd.extend(["--expected-model", args.expected_model])
    if args.allow_motion:
        cmd.append("--allow-motion")
    with (
        (out / "server.log").open("x") as log,
        subprocess.Popen(cmd, stdout=log, stderr=log, pass_fds=(sock.fileno(),)) as proc,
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
                info = run_agent(port, prompt, out, args.provider, args.model)
            info["wall_s"] = time.monotonic() - started
            if args.previous:
                info["previous"] = os.path.relpath(args.previous, out)
            info.update(
                robot_model=health["robot_model"],
                g1_mujoco=health["g1_mujoco"],
                motion_enabled=health["motion_enabled"],
            )
            return info
        finally:
            if proc.poll() is None:
                proc.terminate()


def save_execution(out, info, score=None):
    """Keep transport, policy and task outcomes independent."""
    (run,) = (out / "run").iterdir()
    runs = programs(run)
    info["programs"] = [
        dict(
            file=e["policy_file"],
            sha256=hashlib.sha256((run / e["policy_file"]).read_bytes()).hexdigest(),
            mcp_ok=e["ok"],
            policy=policy_status(e),
            calls=len(e["calls"] or []),
            error=e["error"],
            backend_error=e.get("backend_error"),
        )
        for e in runs
    ]
    # MCP schema rejections happen before dispatch, so the server logs no program.
    if not runs and info.get("mode") == "replay" and not info["program_ok"]:
        reply = json.loads((out / "reply.json").read_text())
        info["rejection"] = reply["result"]["content"][0]["text"]
    if score is not None:
        (out / "score.json").write_text(json.dumps(score, indent=2))
        info["task_success"] = score["success"]
    (out / "execution.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
    if info.get("agent_exit") or (not runs and "rejection" not in info):
        raise SystemExit(f"Experiment incomplete. Check logs in {out}")


def experiment_args(parser):
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt", type=Path)
    mode.add_argument("--policy", type=Path)
    parser.add_argument(
        "--previous", type=Path, help="Include a prior single attempt with --prompt"
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--provider", choices=["codex", "sub2api"], default="codex")
    parser.add_argument("--model", default="gpt-6-luna")
    args = parser.parse_args()
    if args.previous and not args.prompt:
        parser.error("--previous requires --prompt")
    if args.prompt and args.allow_motion and not args.g1_mujoco:
        parser.error("Unattended Agent motion requires a verified G1 MuJoCo backend")
    prompt = args.prompt.read_text() if args.prompt else None
    if args.prompt and not prompt.strip():
        parser.error("--prompt requires a non-empty task")
    if args.previous:
        prompt += feedback(args.previous)
    args.out.mkdir(parents=True, exist_ok=False)
    return args, prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-url", required=True)
    parser.add_argument("--expected-model")
    parser.add_argument("--g1-mujoco", action="store_true", help="Verify G1 simulation identity")
    parser.add_argument(
        "--allow-motion", action="store_true", help="Enable movement for this session"
    )
    args, prompt = experiment_args(parser)
    info = run_client(args.backend_url, args, prompt)
    save_execution(args.out, info)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
