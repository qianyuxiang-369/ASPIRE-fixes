"""Read a completed development trial. No simulator, raw trajectory or evaluator state."""

import base64
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess
import tempfile

from campaign import ROOT
from mcp.types import ImageContent, TextContent


def activity(run):
    (trace,) = run.glob("trace/calls/*/output.json")
    return json.loads(trace.read_bytes()).get("activity", [])


def timeline(calls):
    return [
        {k: c[k] for k in ("index", "tool", "interval_s", "camera", "error") if k in c}
        | ({"overlay": True} if c.get("overlay") else {})
        for c in calls
    ]


@lru_cache(maxsize=1)
def _decoder():
    # Use the very same distribution as the isolated simulator's video encoder.
    return subprocess.check_output(
        [
            ROOT / ".venv-pyrobot-mujoco/bin/python",
            "-IB",
            "-c",
            "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())",
        ],
        text=True,
    ).strip()


def _image(label, src):
    return [
        TextContent(type="text", text=label),
        ImageContent(
            type="image",
            mimeType="image/jpeg" if src.suffix == ".jpg" else "image/png",
            data=base64.b64encode(src.read_bytes()).decode(),
        ),
    ]


def keyframes(run, times):
    """Decode at most five existing frames. Times are seconds from the start of the video."""
    path = run / "media/video-index.json"
    if not path.exists():
        raise ValueError("No recording for this trial")
    info = json.loads(path.read_bytes())
    fps = info["fps"]
    count = info["frames"]["overview"]
    frames = sorted({round(max(0, min((count - 1) / fps, t)) * fps) for t in times})
    select = "+".join(f"eq(n\\,{i})" for i in frames)
    result = []
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(
            [
                _decoder(),
                "-v",
                "error",
                "-nostdin",
                "-threads",
                "1",
                "-i",
                run / "media/videos/overview.mp4",
                "-vf",
                "select=" + select,
                "-fps_mode",
                "passthrough",
                "-frames:v",
                str(len(frames)),
                "-q:v",
                "3",
                "-threads",
                "1",
                Path(tmp) / "%02d.jpg",
            ],
            capture_output=True,
            timeout=30,
        )
        files = sorted(Path(tmp).glob("*.jpg"))
        if proc.returncode or len(files) != len(frames):
            raise ValueError("Cannot decode the requested recording")
        for i, image in zip(frames, files, strict=True):
            result.extend(_image(f"Overview frame {i} at {i / fps:.3f} s", image))
    return result


def review(run, events, *, call=None, event=None, times_s=None):
    """Only completed public calls, relative events and archived media are eligible."""
    if sum(v is not None for v in (call, event, times_s)) != 1:
        raise ValueError("Request exactly one call, event or times_s list")
    frames = []
    details = {}
    if times_s is not None:
        if not 1 <= len(times_s) <= 5 or not all(math.isfinite(t) and t >= 0 for t in times_s):
            raise ValueError("Request 1–5 nonnegative video times in seconds")
        details["requested_s"] = times_s
    elif event is not None:
        if not 0 <= event < len(events):
            raise ValueError("Unknown event index")
        e = events[event]
        details["event"] = e
        call = e.get("call")
        t = e["sim_s"]
        times_s = [t - 0.25, t, t + 0.25]
        if "peak_s" in e:
            times_s.append(e["peak_s"])
    if call is not None:
        calls = activity(run)
        action = next((c for c in calls if c["index"] == call), None)
        if action is None:
            raise ValueError("Unknown activity index")
        details["action"] = action
        if event is None:
            linked = [e for e in events if e.get("call") == call]
            details["events"] = linked
            if "overlay" in action:
                (image,) = (run / "media/overlays").glob(f"*_{call}.jpg")
                frames.extend(_image(f"SAM candidates in {action['camera']}", image))
            if action.get("camera") and action["tool"].startswith("pyrobot."):
                captures = [
                    c for c in calls if c.get("camera") and c["tool"].startswith("pyrobot.")
                ]
                paths = sorted((run / "media/keyframes").glob("*.png"))
                if len(paths) != len(captures):
                    paths = sorted(run.glob("pyrobot/run/*/images/*.png"))
                if len(paths) == len(captures):
                    image = next(
                        p for p in paths if int(p.name.split("_", 2)[1]) == captures.index(action)
                    )
                    frames.extend(_image(action["camera"] + " SDK RGB", image))
            if "interval_s" in action:
                a, b = action["interval_s"]
                if b > a:
                    times_s = [a, (a + b) / 2, b]
            elif linked:
                # Old archives provide event timestamps but no recorded action intervals.
                times_s = [linked[0]["sim_s"], linked[-1]["sim_s"]]
    if times_s:
        try:
            frames += keyframes(run, times_s)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("Video decoder unavailable") from exc
    return [TextContent(type="text", text=json.dumps(details, separators=(",", ":"))), *frames]
