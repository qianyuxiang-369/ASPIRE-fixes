"""Run the regular PyRobot server with passive, per-request SDK timings."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
import time

from pyrobot_sdk import Robot, SessionError

from cap_harness.pyrobot import server


def request_trace(output):
    """Watch the SDK 0.1.0 HTTP boundary, including heartbeat and operation polls."""
    exchange = Robot._exchange.__code__

    def trace(frame, event, arg):
        if frame.f_code is not exchange:
            return None
        frame.f_trace_lines = False
        start = time.monotonic()
        method = frame.f_locals["method"]
        path = frame.f_locals["path"].partition("?")[0]
        if path.startswith("/operations/") and path != "/operations/current":
            path = "/operations/{id}" + ("/result" if path.endswith("/result") else "")
        error = None

        def finish(frame, event, arg):
            nonlocal error
            if event == "exception":
                error = getattr(getattr(arg[1], "error", None), "code", None)
            elif event == "return":
                end = time.monotonic()
                if arg is not None:
                    error = arg.error.code if arg.error else None
                entry = dict(
                    utc=datetime.now(timezone.utc).isoformat(),
                    start=start,
                    end=end,
                    seconds=round(end - start, 6),
                    method=method,
                    path=path,
                    ok=bool(arg and arg.success),
                    error=error,
                )
                try:
                    output.write(json.dumps(entry) + "\n")
                except OSError as exc:
                    print(f"PyRobot trace write failed: {exc}", file=sys.stderr)
            return finish

        return finish

    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--trace-file", type=Path, required=True, help="New JSONL file")
    parser.epilog = "Pass regular cap_harness.pyrobot.server options including --backend-url."
    args, options = parser.parse_known_args()
    sys.argv[1:] = options
    args.trace_file.parent.mkdir(parents=True, exist_ok=True)
    with open(
        args.trace_file,
        "x",
        buffering=1,
        encoding="utf-8",
        opener=lambda path, flags: os.open(path, flags, 0o600),
    ) as output:
        trace = request_trace(output)
        sys.settrace(trace)
        threading.settrace(trace)
        try:
            server.main()
        finally:
            threading.settrace(None)
            sys.settrace(None)


if __name__ == "__main__":
    try:
        main()
    except SessionError as exc:
        raise SystemExit(f"PyRobot session failed: {exc}") from exc
