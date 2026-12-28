"""Resume a table of independent trials and within-series feedback chains."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from pyrobot_experiment import feedback, programs


def read(path):
    return json.loads(path.read_text())


def complete(out, row):
    """Verify the outcome, saved programs and inputs before resuming a row."""
    try:
        info = read(out / "execution.json")
        score = read(out / "score.json")
        index = read(out / "video-index.json")
        if (
            (info.get("agent_exit") and not (info.get("timeout") and info["programs"]))
            or not info["g1_mujoco"]
            or index["frames"]["overview"] < 1
            or not (out / "videos/overview.mp4").stat().st_size
            or not isinstance(score["success"], bool)
            or info["task_success"] != score["success"]
        ):
            return False
        (run,) = (out / "run").iterdir()
        for item in info["programs"]:
            if hashlib.sha256((run / item["file"]).read_bytes()).hexdigest() != item["sha256"]:
                return False
        if row.get("policy"):
            match = (
                hashlib.sha256((out.parent / row["policy"]).read_bytes()).hexdigest()
                == info["sha256"]
            )
        else:
            match = info["model"] == row["model"] and (out / "prompt.txt").read_text() == task_text(
                out.parent, row
            )
        match = (
            match
            and score["task"] == row["task"]
            and score.get("variant", "full") == row.get("variant", "full")
        )
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return False
    if not match:
        raise ValueError(f"Changed inputs for {out.name}, use a new run id")
    return True


def task_text(root, row):
    parts = [
        root / "base",
        root / row["task"],
        root / ("online" if row["mode"] == "online" else "single"),
    ]
    text = "".join(p.read_text() for p in parts)
    if row["previous"]:
        text += previous_result(root / row["previous"])
    return text


def previous_result(out):
    (run,) = (out / "run").iterdir()
    attempts = programs(run)
    if len(attempts) == 1 and not read(out / "execution.json").get("timeout"):
        return feedback(out)
    if not attempts:
        return "\n上一轮未提交程序。请提交完整程序。"
    # A syntax rejection may precede an execution. Never splice programs together.
    event = next((e for e in reversed(attempts) if e["calls"]), attempts[-1])
    return (
        "\n上一轮最后执行或提交的独立程序和结果如下。当前场景已重置，请自主改进。\n"
        + event["args"]["code"]
        + "\n"
        + json.dumps(
            dict(
                error=event["error"],
                calls=event["calls"],
                backend_error=event["backend_error"],
                evaluation=read(out / "score.json"),
            ),
            ensure_ascii=False,
        )
    )


def run_row(root, row, port):
    name = row["run_id"]
    out = root / name
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[2] / "scripts/pyrobot_g1_swap.py"),
        "--strict-score",
        "--video",
        "--solver-port",
        str(port),
        "--task",
        row["task"],
        "--out",
        str(out),
    ]
    if row.get("variant"):
        cmd.extend(["--variant", row["variant"]])
    if row.get("policy"):
        cmd.extend(["--policy", str(root / row["policy"])])
    else:
        online = row["mode"] == "online"
        prompt = root / (name + ".txt")
        prompt.write_text(task_text(root, row))
        cmd.extend(["--prompt", str(prompt), "--model", row["model"]])
        if online:
            cmd.append("--online")
    if out.exists():
        out.rename(root / f"{name}.interrupted-{time.time_ns()}")
    with (root / f"{name}.log").open("a") as stream:
        proc = subprocess.run(cmd, stdout=stream, stderr=stream, check=False)
    if not complete(out, row):
        raise RuntimeError(f"{name} exited {proc.returncode}, see {name}.log and agent.log")
    return name


def run(table, port, workers):
    root = table.parent
    with table.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    done = {r["run_id"] for r in rows if complete(root / r["run_id"], r)}
    pending = {r["run_id"]: r for r in rows if r["run_id"] not in done}
    if len(done) + len(pending) != len(rows):
        raise ValueError("Duplicate run ids")
    running = set()
    with ThreadPoolExecutor(workers) as pool:
        while pending or running:
            for name, row in list(pending.items()):
                if len(running) >= workers:
                    break
                if row.get("previous") and row["previous"] not in done:
                    continue
                running.add(pool.submit(run_row, root, row, port))
                del pending[name]
            if not running:
                raise ValueError("Missing or cyclic feedback dependency")
            future = next(as_completed(running))
            running.remove(future)
            done.add(future.result())
            print(time.strftime("%T"), future.result(), len(done), "/", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("--solver-port", required=True, type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with args.table.open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.table, args.solver_port, args.workers)
