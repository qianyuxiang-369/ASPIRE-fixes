"""Capture a single fixed-base MuJoCo run and render a third-person MP4 offline.

Run this in a dedicated process. The recording adapter adds a read-only sample
hook. Only the renderer sees the recorded generalized coordinates. The policy
and the strict evaluator run normally. A recording is separate from a batch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FPS = 25


def record(folder: Path, case: int, seed: int):
    import mujoco

    from cap_harness.run import run_program
    from cap_harness.tabletop_s2 import adapter

    folder.mkdir(parents=True, exist_ok=False)
    frames = []

    class RecordingAdapter(adapter.TabletopS2Adapter):
        def reset(self, task_ref, seed):
            obs = super().reset(task_ref, seed)
            plant = self.native_env
            mujoco.mj_saveModel(plant.model, str(folder / "world.mjb"))

            def sample():
                data = plant.data
                frames.append(
                    (data.time, data.qpos.copy(), data.mocap_pos.copy(), data.mocap_quat.copy())
                )
                return {}

            if plant.step % 20 == 0:
                sample()
            plant.audit.hooks.append(sample)
            return obs

    with patch.object(adapter, "TabletopS2Adapter", RecordingAdapter):
        outcome = run_program(
            benchmark="tabletop_s2",
            suite="fixed_robot_v7_12",
            task_id=case,
            seed=seed,
            program_path=ROOT / "examples/tabletop_s2/assembly.py",
            output_root=folder / "run",
            capture_videos=False,
            flat_layout=True,
        )
    if not outcome.program_ok or len(frames) < 2:
        raise RuntimeError(f"No motion recording. Inspect {outcome.run_dir}")
    np.savez(
        folder / "frames.npz",
        **dict(zip(("time", "qpos", "pos", "quat"), map(np.asarray, zip(*frames)))),
    )


def render(folder: Path, dest: Path):
    import imageio_ffmpeg
    import mujoco as mj
    from PIL import Image, ImageDraw, ImageFont
    from scipy.ndimage import gaussian_filter1d

    (run,) = (folder / "run").glob("*/*/run.json")
    metadata = json.loads(run.read_text())
    result = json.loads((run.parent / "outcome.json").read_text())
    score = json.loads((run.parent / "evaluation/success_diagnostics.json").read_text())
    if (
        metadata["status"] != "finalized"
        or not result["program_ok"]
        or result["task_success"] != score["strict_score"]
    ):
        raise ValueError("A finalized run and matching strict evaluation are required")
    model = mj.MjModel.from_binary_path(str(folder / "world.mjb"))
    data = mj.MjData(model)
    model.vis.headlight.active = 1
    model.vis.headlight.ambient[:] = 0.56
    model.vis.headlight.diffuse[:] = 0.77
    model.vis.headlight.specular[:] = 0.22
    model.vis.quality.offsamples = 4
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 720
    # The room scan has holes outside the working cameras' field of view.
    # Hide only this background mesh in the offline rendering copy.
    background = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "observed_background")
    if background >= 0:
        model.geom_rgba[background, 3] = 0
    with np.load(folder / "frames.npz") as f:
        times, qpos, pos, quat = (f[k] for k in ("time", "qpos", "pos", "quat"))
    if len(times) < 2 or not np.allclose(np.diff(times), 1 / FPS, atol=0.0021):
        raise ValueError("Expected complete 25 Hz simulation samples")

    def restore(i):
        data.qpos[:] = qpos[i]
        data.mocap_pos[:] = pos[i]
        data.mocap_quat[:] = quat[i]
        mj.mj_forward(model, data)
        return data.body("workpiece").xpos.copy()

    n = len(times)
    points = np.stack([restore(i) for i in range(n)])
    center = (points.min(0) + points.max(0)) / 2
    center[2] = 0.946
    follow = gaussian_filter1d(points, 16, axis=0, mode="nearest")
    # These labels locate the motions in a successful replay. Only the
    # independent score, never these timing heuristics, sets the pass label.
    peak = np.flatnonzero(points[:, 2] > 0.985)
    starts = []
    if score["strict_score"] and len(peak):
        raised = np.flatnonzero(points[:, 2] > points[0, 2] + 0.10)
        rests = np.flatnonzero(points[: peak[-1], 2] < 0.93)
        if len(raised) and len(rests):
            starts = [raised[0], max(peak[0] + 100, rests[-1] - 80), peak[-1]]
    cam = mj.MjvCamera()
    regular = ImageFont.truetype("DejaVuSans.ttf", 19)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 23)

    def ease(f):
        x = min(1, max(0, f))
        return x * x * (3 - 2 * x)

    dest.parent.mkdir(parents=True, exist_ok=True)
    encoder = imageio_ffmpeg.write_frames(
        str(dest),
        (1280, 720),
        fps=FPS,
        codec="libx264",
        quality=None,
        output_params=[
            "-crf",
            "17",
            "-preset",
            "veryfast",
            "-threads",
            "4",
            "-movflags",
            "+faststart",
        ],
    )
    encoder.send(None)
    try:
        with mj.Renderer(model, 610, 1280) as renderer:
            for i in range(n):
                restore(i)
                zoom = ease(i / 90)
                a = ease((i - starts[0]) / 110) if starts else 0
                b = ease((i - starts[2] + 24) / 70) if starts else 0
                cam.azimuth = 138 - 31 * a - 18 * b
                cam.elevation = -33 - 6 * a + 17 * b
                cam.distance = 1.1 - 0.52 * zoom - 0.1 * a + 0.035 * b
                cam.lookat[:] = 0.87 * zoom * follow[i] + (1 - 0.87 * zoom) * center + [0, 0, 0.043]
                renderer.update_scene(data, camera=cam)
                image = Image.new("RGB", (1280, 720), "#0e1a29")
                image.paste(Image.fromarray(renderer.render()), (0, 52))
                draw = ImageDraw.Draw(image)
                draw.text((24, 11), "ASPIRE   /   TABLETOP S2", font=title, fill="white")
                header = (
                    f"FIXED BASE     /     CASE {metadata['task_id']:02d}     /     "
                    f"SEED {metadata['seed']}     /     {i / FPS:05.2f} s"
                )
                draw.text((1252, 26), header, font=regular, anchor="rm", fill="#dde8ed")
                slot = sum(i >= k for k in starts)
                labels = (
                    ["Pick & lift", "Rotary seating", "Regrasp", "Spindle insertion"]
                    if starts
                    else ["Replay"]
                )
                for j, label in enumerate(labels):
                    draw.text(
                        (26 + j * 268, 679),
                        f"{j + 1:02d}   {label}",
                        font=bold,
                        fill="#63ead4" if j == slot else "#9faec2",
                    )
                draw.rectangle([0, 659, int((i + 1) / n * 1280), 662], fill="#63ead4")
                if i >= n - 18:
                    passed = score["strict_score"]
                    draw.text(
                        (1252, 690),
                        "STRICT PASS" if passed else "FAILED",
                        font=bold,
                        anchor="rm",
                        fill="#63ead4" if passed else "#f4a46e",
                    )
                encoder.send(image.tobytes())
            for _ in range(36):
                encoder.send(image.tobytes())
    finally:
        encoder.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Fresh capture directory or an existing replay")
    parser.add_argument("--case", type=int, choices=range(12), default=8)
    parser.add_argument("--seed", type=int, choices=range(3), default=0)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.render_only:
        record(args.folder, args.case, args.seed)
    render(args.folder, args.output or args.folder / "replay.mp4")
