"""Session-local, lossless array transport for MCP's JSON boundary."""

from __future__ import annotations

import base64
from dataclasses import fields, is_dataclass
import math
from pathlib import Path
import secrets
import tempfile
import threading

import numpy as np

CHUNK_BYTES = 65536


class ArrayStore:
    """Keep only explicitly returned arrays. Never accept client paths or pickle."""

    def __init__(self, persist_dir: Path | None = None):
        if persist_dir is not None:
            self._directory = None
            self._root = Path(persist_dir)
            self._root.mkdir(parents=True, exist_ok=True)
        else:
            self._directory = tempfile.TemporaryDirectory(prefix="aspire-pyrobot-")
            self._root = Path(self._directory.name)
        self._paths: dict[str, Path] = {}
        self._lock = threading.Lock()

    def close(self):
        with self._lock:
            self._paths.clear()
            if self._directory is not None:
                self._directory.cleanup()

    def load(self, ref: str) -> np.ndarray:
        with self._lock:
            if not isinstance(ref, str) or ref not in self._paths:
                raise ValueError("unknown or expired array reference")
            path = self._paths[ref]
        return np.load(path, allow_pickle=False, mmap_mode="r")

    def read(self, ref: str, offset: int = 0, length: int = CHUNK_BYTES) -> dict:
        array = self.load(ref)
        if not 0 <= offset <= array.nbytes or not 1 <= length <= CHUNK_BYTES:
            raise ValueError("invalid byte range")
        raw = array.reshape(-1).view(np.uint8)[offset : offset + length]
        return {
            "ref": ref,
            "offset": offset,
            "nbytes": array.nbytes,
            "base64": base64.b64encode(raw).decode("ascii"),
            "next_offset": offset + raw.size if offset + raw.size < array.nbytes else None,
        }

    def export(self, value):
        """Preserve values and NaN bit patterns without copying arrays into JSON."""
        refs = {}

        def encode(item):
            if isinstance(item, np.ndarray):
                if item.dtype.hasobject:
                    raise ValueError("only non-object arrays can be exported")
                if id(item) not in refs:
                    ref = secrets.token_hex(16)
                    data = np.asarray(item, order="C")
                    with self._lock:
                        path = self._root / (ref + ".npy")
                        np.save(path, data, allow_pickle=False)
                        self._paths[ref] = path
                    refs[id(item)] = {
                        "ref": ref,
                        "dtype": data.dtype.str,
                        "shape": list(data.shape),
                        "order": "C",
                        "nbytes": data.nbytes,
                    }
                return refs[id(item)]
            if isinstance(item, np.dtype):
                return item.str
            if isinstance(item, np.generic):
                return encode(item.item())
            if is_dataclass(item):
                return {field.name: encode(getattr(item, field.name)) for field in fields(item)}
            if isinstance(item, dict):
                return {k: encode(v) for k, v in item.items()}
            if isinstance(item, (list, tuple)):
                return [encode(v) for v in item]
            if isinstance(item, float) and not math.isfinite(item):
                return {"nonfinite": str(item)}
            if item is None or isinstance(item, (str, bool, float, int)):
                return item
            raise ValueError(f"unsupported policy result type {type(item).__name__}")

        return encode(value)
