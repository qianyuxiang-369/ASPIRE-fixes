"""Run a frozen SDK policy on a fresh loopback simulation in its own interpreter."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from cap_harness.artifacts import RunRecorder
from cap_harness.environments import camera_size, repository_root
from cap_harness.pyrobot.extensions import features, provider_env
from cap_harness.pyrobot.tasks import HAND_PROFILE, HORIZON, TASKS
from cap_harness.run import RunOutcome

ROOT = repository_root()


def _repos():
    return Path(os.getenv("PYROBOT_REPOS", ROOT / ".venv-pyrobot/repos")).resolve()


def _layout_angle():
    return str(float(os.getenv("ASPIRE_PYROBOT_LAYOUT_YAW_DEG", "0")))


def simulation_fingerprint() -> str:
    """Invalidate resumed validation when the scene, controller or evaluation changes."""
    import pyrobot_sdk

    repos = _repos()
    backend = repos / "pyrobotool_backend"
    scene = repos / "pyrobot-sdk/examples/G1-swap"
    profile = backend / "configs/robots/agibot_g1"
    files = [
        HAND_PROFILE,
        ROOT / "scripts/pyrobot_g1_swap.py",
        ROOT / "scripts/pyrobot_experiment.py",
        scene / "scene.xml",
        scene / "robot.xml",
        scene / "hand.py",
        ROOT / "experiments/pyrobot/clearance.py",
        profile / "camera_calibration.json",
        profile / "profile.json",
        profile / "model.urdf",
        backend / "scripts/g1_mujoco.py",
        backend / "src/pyrobot_backend/robot_actions.py",
    ]
    for directory in (
        ROOT / "scripts/pyrobot_swap",
        ROOT / "src/cap_harness/pyrobot",
        Path(pyrobot_sdk.__file__).parent,
        repos / "rosbridge/kinematic_solver",
    ):
        files.extend(sorted(p for p in directory.glob("*.py") if not p.name.startswith("test_")))
    digest = hashlib.sha256()
    digest.update(_layout_angle().encode())
    files.extend(sorted((scene / "meshes").glob("*.STL")))
    if os.getenv("ASPIRE_PYROBOT_TRAJECTORY") == "1":
        digest.update(b"joint-trajectory")
        files.append(backend / "src/pyrobot_backend/g1_execution.py")
    flags = features()
    core = ROOT / "src/cap_harness"
    algorithms = ROOT / "experiments/pyrobot"
    digest.update(json.dumps([flags, provider_env(flags)], sort_keys=True).encode())
    if flags["planning"] or flags["scene"]:
        files.extend([algorithms / "plan.py", algorithms / "g1_model.py"])
    if flags["planning"] or flags["scene"] or os.getenv("ASPIRE_PYROBOT_FEEDBACK") == "1":
        files.append(algorithms / "preflight.py")
        files.append(core / "artifacts.py")
    if os.getenv("ASPIRE_PYROBOT_FEEDBACK") == "1":
        digest.update(b"process-feedback")
    if flags["scene"] or flags["vision"]:
        files.extend([core / "geometry.py", core / "contracts.py"])
    if flags["curobo"]:
        files.extend([algorithms / "gpu_plan.py", algorithms / "trajectory.py"])
    for key, provider in (("vision", "sam3"), ("grasps", "graspnet"), ("curobo", "curobo")):
        if flags[key]:
            files.extend(sorted((core / "providers" / provider).glob("*.py")))
    for path in files:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _simulate(recorder, seed, task):
    repos = _repos()
    backend = repos / "pyrobotool_backend"
    # The Backend's bundled robo_rosbridge takes precedence over the solver checkout.
    paths = (backend, backend / "src", backend / "third_party", repos / "rosbridge")
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        PYTHONDONTWRITEBYTECODE="1",
        PYROBOT_REPOS=str(repos),
        OPENBLAS_NUM_THREADS="1",
    )
    env.setdefault("MUJOCO_GL", "egl")
    out = recorder.root / "pyrobot"
    command = [
        ROOT / ".venv-pyrobot-mujoco/bin/python",
        "-B",
        ROOT / "scripts/pyrobot_g1_swap.py",
        "--seed",
        str(seed),
        "--layout-yaw-deg",
        _layout_angle(),
        "--task",
        task,
        "--max-steps",
        str(recorder.max_steps),
        "--policy",
        recorder.root / "source/program.py",
        "--out",
        out,
    ]
    if recorder.capture_videos:
        command.append("--video")
    log = recorder.root / "logs/simulation.log"
    with log.open("w") as stream:
        proc = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"G1 simulation exited {proc.returncode}, see {log}")
    return out


def run_simulation(
    *,
    suite,
    task_id,
    seed,
    program_path,
    output_root,
    max_steps,
    camera_width,
    camera_height,
    model_trace,
    flat_layout,
    capture_videos,
):
    if suite != "g1_swap" or not 0 <= task_id < len(TASKS):
        raise ValueError(f"Unknown pyrobot-sim task: {suite}/{task_id}")
    if (camera_width, camera_height) != camera_size("pyrobot-sim", None, None):
        raise ValueError("G1-swap uses fixed SDK camera calibration and cannot resize observations")
    task = TASKS[task_id]
    recorder = RunRecorder(
        output_root=output_root,
        benchmark="pyrobot-sim",
        suite=suite,
        task_id=task_id,
        task_name=task,
        seed=seed,
        max_steps=max_steps or HORIZON,
        camera_width=camera_width,
        camera_height=camera_height,
        flat_layout=flat_layout,
        capture_videos=capture_videos,
        step_video=False,
    )
    root = recorder.root
    try:
        fingerprint = simulation_fingerprint()
        recorder.save_program(program_path)
        recorder.import_model_trace(model_trace)
        with recorder.span(
            "pyrobot.simulation", category="program", inputs={"seed": seed, "task": task}
        ) as span:
            out = _simulate(recorder, seed, task)
            info = json.loads((out / "execution.json").read_text())
            score = json.loads((out / "score.json").read_text())
            (run,) = (out / "run").iterdir()
            if "rejection" in info:
                event = dict(calls=[], error=info["rejection"], result=None)
            else:
                with (run / "events.jsonl").open() as stream:
                    (event,) = (
                        e for e in map(json.loads, stream) if e["tool"] == "cap_run_program"
                    )
            recorder.step_count = info["motion_steps"]
            recorder.frequency = 1 / info["timestep"]
            recorder.truncated = info["truncated"]
            program_ok = info["program_ok"] and not recorder.truncated
            error = event["error"] or event.get("backend_error")
            trace = {"calls": event["calls"], "error": error}
            if activity := event.get("activity"):
                trace["activity"] = [
                    {k: v for k, v in row.items() if k not in ("start_ns", "end_ns")}
                    for row in activity
                ]
                if "call_intervals_s" in info:
                    for row, times in zip(trace["activity"], info["call_intervals_s"], strict=True):
                        row["interval_s"] = times
            span.output(trace, ok=program_ok)
        recorder.identity["simulation"] = {
            key: info[key] for key in ("condition", "camera", "solver", "timestep")
        }
        recorder.identity["simulation"]["sdk_version"] = json.loads(
            (run / "session.json").read_text()
        )["capabilities"]["sdk_version"]
        recorder.identity["simulation"].update(
            trajectory_hz=info["trajectory_hz"], sha256=fingerprint
        )
        protocol_success = program_ok and score["success"]
        if "events" in info:
            score["events"] = info["events"]
        recorder.save_protocol_evidence(dict(score, protocol_success=protocol_success))
        with (out / "states.jsonl").open() as stream:
            shutil.copyfileobj(stream, recorder.steps)
        (out / "states.jsonl").unlink()
        for image in (run / "images").glob("*.png"):
            (root / "media/keyframes" / image.name).hardlink_to(image)
        for image in (run / "overlays").glob("*.jpg"):
            folder = root / "media/overlays"
            folder.mkdir(exist_ok=True)
            (folder / image.name).hardlink_to(image)
        index = None
        if capture_videos:
            index = json.loads((out / "video-index.json").read_text())
            (out / "videos/overview.mp4").replace(root / "media/videos/overview.mp4")
        if recorder.truncated:
            reason = "step_limit"
        elif not program_ok:
            reason = "program_error"
        else:
            reason = "task_succeeded" if score["success"] else "program_completed"
        recorder.finalize(
            program_ok=program_ok,
            task_success=score["success"],
            protocol_success=protocol_success,
            termination_reason=reason,
            program_result=event["result"],
            error=error,
            video_index=index,
        )
        return RunOutcome(root, program_ok, score["success"], protocol_success, reason)
    except BaseException as exc:
        recorder.close_incomplete(exc)
        raise
