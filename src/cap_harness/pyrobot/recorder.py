"""Persistent run logging for real-robot debugging and offline replay."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
from typing import Any

import numpy as np
from PIL import Image


def _safe_label(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "frame"


def _allocate_run_dir(base_dir: Path) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    for idx in range(1, 10000):
        candidate = base_dir / f"{stamp}_{idx:03d}"
        try:
            candidate.mkdir(exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"could not allocate unique run directory under {base_dir}")


class RunRecorder:
    """Record every MCP call, policy source, structured reply and captured RGB frame."""

    def __init__(self, log_dir: Path, metadata: dict[str, Any]):
        self.root = _allocate_run_dir(Path(log_dir))
        self.policies_dir = self.root / "policies"
        self.images_dir = self.root / "images"
        self.arrays_dir = self.root / "arrays"
        self.events_path = self.root / "events.jsonl"
        self.policies_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.arrays_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seq = 0
        header = {
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            **metadata,
        }
        (self.root / "session.json").write_text(
            json.dumps(header, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )

    def record(
        self,
        *,
        tool: str,
        args: dict[str, Any],
        value: dict[str, Any],
        frames: dict[str, Any],
        elapsed_s: float,
        activity: list[dict] | None = None,
    ) -> None:
        with self._lock:
            self._seq += 1
            seq = self._seq
        policy_file = None
        if tool == "cap_run_program" and isinstance(args.get("code"), str):
            policy_rel = Path("policies") / f"{seq:04d}.py"
            (self.root / policy_rel).write_bytes(args["code"].encode("utf-8"))
            policy_file = str(policy_rel)
        image_files: list[str] = []
        for idx, (label, frame) in enumerate(frames.items()):
            img_rel = Path("images") / f"{seq:04d}_{idx:02d}_{_safe_label(label)}.png"
            Image.fromarray(np.asarray(frame)).save(self.root / img_rel)
            image_files.append(str(img_rel))
        logged_result = value.get("result")
        if (
            tool == "cap_read_array"
            and isinstance(logged_result, dict)
            and isinstance(logged_result.get("base64"), str)
        ):
            logged_result = {
                **logged_result,
                "base64": f"<{len(logged_result['base64'])} chars omitted>",
            }
        entry = {
            "seq": seq,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(elapsed_s, 4),
            "tool": tool,
            "args": args,
            "ok": value.get("ok"),
            "calls": value.get("calls"),
            "backend_error": value.get("backend_error"),
            "preview_error": value.get("preview_error"),
            "session_status": value.get("session_status"),
            "motion_locked": value.get("motion_locked"),
            "error": value.get("error"),
            "result": logged_result,
            "policy_file": policy_file,
            "image_files": image_files,
        }
        if activity:
            for call in activity:
                if masks := call.pop("_masks", None):
                    try:
                        from cap_harness.artifacts import RunRecorder as EpisodeRecorder

                        image, candidates = EpisodeRecorder.render_masks(*masks)
                        directory = self.root / "overlays"
                        directory.mkdir(exist_ok=True)
                        image.save(directory / f"{seq:04d}_{call['index']}.jpg", quality=85)
                        call["overlay"] = candidates
                    except Exception as exc:
                        call["overlay_error"] = type(exc).__name__
            entry["activity"] = activity
        line = json.dumps(entry, ensure_ascii=False, default=str) + "\n"
        with self._lock, self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(line)

    def record_shutdown(self, outcome: dict[str, Any]) -> None:
        with self._lock:
            self._seq += 1
            seq = self._seq
            entry = {
                "seq": seq,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "tool": "_shutdown_stop",
                **outcome,
            }
            line = json.dumps(entry, ensure_ascii=False, default=str) + "\n"
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
