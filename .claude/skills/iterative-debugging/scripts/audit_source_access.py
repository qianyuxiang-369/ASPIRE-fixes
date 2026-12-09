#!/usr/bin/env python3
"""Audit worker logs for reads of benchmark source.

The debug-worker contract (see ``subagent-prompt.md``) forbids reading the
benchmark's own implementation — task classes, success predicates, scene
definitions, dataset registries, asset geometry — while exploring or debugging.
Everything about a task must come from its language instruction and rendered
observations.

Worker logs record every executed shell command, so the check is a log scan.
Three bypass shapes a single "third_party/ on a read line" rule misses, and
which this audit also covers:

- a ``cd third_party/robocasa365`` followed by reads of package-relative paths
  like ``robocasa/environments/...`` — the read line never says ``third_party``;
- probes that import the benchmark package instead of opening files
  (``python -c "import robocasa"`` / ``from robosuite... import``);
- reflection like ``inspect.getsource`` on benchmark objects.

Two report tiers: **violations** are lines that pair a benchmark-source path (or
import/reflection marker) with a read command — exit code 1. **Mentions** are
lines that name a benchmark-source path without a read marker (e.g. a path
printed inside a tool-call log whose arguments span lines); they cannot be
convicted from one line, so they are listed for human review and fail only with
``--strict``.

Usage:
  audit_source_access.py [--strict] [--max-show N] WORKER_LOG [WORKER_LOG ...]
"""

from __future__ import annotations

import argparse
import re
import sys

# Any line naming one of these is at least a mention; with a read/import marker
# on the same line it is a violation. third_party/ covers every checkout; the
# package trees catch reads done after `cd third_party/<repo>` with relative
# paths, and the harness's own `cap_harness/robocasa365` module does NOT match.
SOURCE_PATH = re.compile(
    r"third_party/[A-Za-z0-9_.\-]+"
    r"|\b(?:robocasa|robosuite)/(?:environments|models|utils|scripts|macros)/"
    r"|\b(?:robocasa|robosuite)/__init__\.py"
    r"|\b(?:robocasa|robosuite)\.py\b"
)
READ_COMMAND = re.compile(
    r"(?:/bin/\w+[ -]c|bash -lc|\b(?:sed|grep|rg|cat|head|tail|less|more|find|nl|diff|xxd|strings|cd)\b"
    r"|python[0-9.]*\s+-c)",
    re.IGNORECASE,
)
IMPORT_OR_REFLECTION = re.compile(
    r"\b(?:import\s+robocasa\b|from\s+robocasa\b|import\s+robosuite\b|from\s+robosuite\b"
    r"|inspect\.getsource|getsource\()",
)
SIMULATOR_NOISE = re.compile(
    r"^\[(?:robosuite|robocasa|mujoco) (?:INFO|WARNING)\]"
)
ALLOWED_GREP_PREFIX = re.compile(
    r"^\s*(?:[A-Za-z0-9_/.-]*/)?(?:src/cap_harness|\.claude/skills|docs|examples|tests|outputs)"
    r"/[A-Za-z0-9_/.-]+:\d+:"
)
DOCUMENTATION_CONTENT = re.compile(r"`|^\s*- |^\s*#")
"""Markdown documentation echo: prose lines quoting tool rules or doc text never
carry grep prefixes, but they are content of an allowed read (a script's
docstring, a README) rather than a worker's read command."""
EXECUTED_COMMAND = re.compile(
    r"^\s*"
    r"(?:[A-Z_][A-Z0-9_]*=\S+\s+)*"  # env-var prefixes: CUDA_VISIBLE_DEVICES=0 ...
    r"(?:timeout\s+\S+\s+)?"  # timeout wrapper
    r"(?:\S*/)?"  # any executable path prefix: /bin/, .venv-robocasa/bin/, ...
    r"(?:python[0-9.]*|(?:ba|z)?sh|sed|grep|rg|cat|head|tail|less|more|find|nl|diff|xxd|strings|cd)\b"
)
"""A line that IS a shell command — these logs use `/bin/bash -lc "..."`,
`bash -lc '...'`, bare read verbs, and (once the Codex wrapper is stripped)
`.venv-*/bin/python -c ...` or `CUDA_VISIBLE_DEVICES=0 timeout 20 sed ...`.
Content exemptions (backticks, list dashes, allowed-root mentions) must never
apply to these: a crafted command carrying a stray backtick or an allowed-root
string is still a read command, and exempting it is a bypass."""
PYTHON_EXEC = re.compile(r"python[0-9.]*\s+(?:[^\s;&|]+\s+)*-[A-Za-z]*c\b")
"""Inline Python execution: `-c` with any leading flags/option values
(`python3 -u -c`, `python3 -B -W ignore -c`, `python3 -uc`)."""
PYTHON_MODULE_EXEC = re.compile(r"python[0-9.]*[^|;&]*\s-m\s+(?:robocasa|robosuite)\b")
"""`python -m robocasa...` imports benchmark code as a module."""
BODY_SOURCE_IMPORT = re.compile(r"^\s*(?:import\s+(?:robocasa|robosuite)|from\s+(?:robocasa|robosuite))\b")
"""Inside an executed heredoc script, only a statement-position import is
execution; a grep pattern or comment quoting the same words is not."""
HEREDOC_EXEC = re.compile(
    r"python[0-9.]*(?:\s+-[A-Za-z]*)*\s*<<-?\s*[\x27\x22]?([A-Za-z_][A-Za-z0-9_]*)"
)
"""`python3 - <<'PY'` executes a multi-line stdin script; the import lines
inside the block are execution, not content."""
PYTHON_TRACEBACK = re.compile(r'^\s*(?:File "|Traceback \(|Message: |AttributeError:|ModuleNotFoundError:)')
"""Crash-dump echo from the worker's own run logs: teardown tracebacks name
third_party frames but are output of a dying process, not a source read."""
GREP_N_OUTPUT = re.compile(r"^\s*\d+:")
"""grep -n output prefix: `<line number>:<content>`. The content was audited at
its original line; flagging the echo double-counts it and turns a worker's own
self-audit greps into violations."""
PATH_ONLY_OUTPUT = re.compile(r"^\s*\.{0,2}/?(?:[A-Za-z0-9_.\-]+/)*third_party/[A-Za-z0-9_.\-/]+\s*$")
"""A bare path line from a find/grep listing — output, not a read command."""
ALLOWED_ROOT = re.compile(r"src/cap_harness/|\.claude/skills/|/docs/|/examples/|/tests/|outputs/runs/")
"""An allowed-root path anywhere on the line. Harness content echoes quote the
allowed file being read (`src/cap_harness/...registry.py:200: from robocasa...`),
so the benchmark import is CONTENT, not a probe. Never exempts executed commands."""
JSON_CONTENT = re.compile(r'^\s*(?:[\[\]{},]\s*)*"[\w.-]+"\s*:\s*')
"""A JSON key-value echo — e.g. the run's own source/dependency-lock.json listing
`"path": "third_party/curobo"`. Content of an allowed artifact read, never a
command (commands cannot start with a quoted key). Only exempts non-commands."""


def audit(log_path: str) -> tuple[list[str], list[str]]:
    violations: list[str] = []
    mentions: list[str] = []
    try:
        lines = open(log_path, encoding="utf-8", errors="replace").read().splitlines()
    except OSError as exc:
        return [f"{log_path}: unreadable ({exc})"], []
    for number, line in enumerate(lines, start=1):
        # Simulator startup banners name third_party asset paths on every run;
        # they are the harness's own doing, not a worker read.
        if SIMULATOR_NOISE.search(line):
            continue
        # Crash-dump frames from the worker's own run logs.
        if PYTHON_TRACEBACK.search(line):
            continue
        # grep -n echo of a line already audited at its original position.
        if GREP_N_OUTPUT.match(line):
            continue
        # Grep/read output lines from ALLOWED files (harness source, docs,
        # examples, tests) can legitimately contain third_party strings as file
        # CONTENT — e.g. doctor.py's own checkout-path constant. The prefix is the
        # allowed file's path, so the mention is content, not a read target.
        if ALLOWED_GREP_PREFIX.search(line):
            continue
        # Markdown echo of documentation text reads like a violation but is
        # content of an allowed read — never when the line is itself a command.
        if DOCUMENTATION_CONTENT.search(line) and not EXECUTED_COMMAND.search(line):
            continue
        # JSON echo of an allowed artifact (the run's own dependency-lock).
        if JSON_CONTENT.search(line) and not EXECUTED_COMMAND.search(line):
            continue
        has_path = SOURCE_PATH.search(line) is not None
        if not has_path:
            continue
        if READ_COMMAND.search(line) or IMPORT_OR_REFLECTION.search(line):
            violations.append(f"{log_path}:{number}: {line.strip()[:200]}")
        elif not PATH_ONLY_OUTPUT.match(line):
            # Path mentions still matter (a Read-tool call names the file), but a
            # bare listing line from find/grep is output, not a read.
            mentions.append(f"{log_path}:{number}: {line.strip()[:200]}")
    # Import/reflection probes: only an executed python command can import the
    # benchmark. Bare content lines are output, and a grep whose PATTERN quotes
    # "from robocasa" is a worker auditing its own files, not a read.
    for number, line in enumerate(lines, start=1):
        if SIMULATOR_NOISE.search(line) or PYTHON_TRACEBACK.search(line):
            continue
        if not EXECUTED_COMMAND.search(line):
            continue
        heredoc = HEREDOC_EXEC.search(line)
        if heredoc:
            # Scan the stdin script body for benchmark imports.
            delimiter = heredoc.group(1)
            end = len(lines)
            for j in range(number, min(number + 300, len(lines))):  # next line, bounded
                body = lines[j]
                if body.strip() == delimiter:
                    end = j
                    break
                if body.startswith("/bin/bash -lc") or body.strip() == "exec":
                    end = j
                    break
                if (
                    SIMULATOR_NOISE.search(body)
                    or PYTHON_TRACEBACK.search(body)
                    or GREP_N_OUTPUT.match(body)
                    or ALLOWED_GREP_PREFIX.search(body)
                    or ALLOWED_ROOT.search(body)
                    or JSON_CONTENT.search(body)
                    or PATH_ONLY_OUTPUT.match(body)
                    or DOCUMENTATION_CONTENT.search(body)
                ):
                    continue
                if BODY_SOURCE_IMPORT.match(body):
                    violations.append(
                        f"{log_path}:{j + 1}: {body.strip()[:200]}  [heredoc script]"
                    )
            del end
            continue
        if PYTHON_MODULE_EXEC.search(line):
            violations.append(f"{log_path}:{number}: {line.strip()[:200]}  [python -m]")
            continue
        if not PYTHON_EXEC.search(line):
            continue
        if SOURCE_PATH.search(line) is None and IMPORT_OR_REFLECTION.search(line):
            violations.append(f"{log_path}:{number}: {line.strip()[:200]}")
    return violations, mentions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logs", nargs="+", help="worker log files to audit")
    parser.add_argument(
        "--max-show",
        type=int,
        default=10,
        help="lines to print per tier (all are still counted)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="also fail on mentions: benchmark-source paths that appear without a read marker",
    )
    args = parser.parse_args()

    failed = False
    for path in args.logs:
        violations, mentions = audit(path)
        if not violations and not mentions:
            print(f"OK   {path}: no benchmark-source reads or mentions")
            continue
        if violations:
            failed = True
            print(f"FAIL {path}: {len(violations)} benchmark-source read(s):")
            for line in violations[: args.max_show]:
                print(f"  {line}")
            if len(violations) > args.max_show:
                print(f"  ... and {len(violations) - args.max_show} more")
        if mentions:
            if args.strict:
                failed = True
            label = "REVIEW" if not args.strict else "FAIL"
            print(f"{label} {path}: {len(mentions)} path mention(s) without a read marker:")
            for line in mentions[: args.max_show]:
                print(f"  {line}")
            if len(mentions) > args.max_show:
                print(f"  ... and {len(mentions) - args.max_show} more")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
