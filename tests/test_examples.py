from __future__ import annotations

import ast
from pathlib import Path

import pytest

from cap_harness.runtime import _ProgramValidator

# Host-side simulator gates deliberately import native dependencies.
HOST_ENTRY_POINTS = {
    Path("examples/tabletop_s2/fixed_robot_gate.py"),
    Path("examples/tabletop_s2/scripted_gate.py"),
}
EXAMPLE_PROGRAMS = tuple(
    str(path) for path in sorted(Path("examples").glob("**/*.py"))
    if path not in HOST_ENTRY_POINTS
)


@pytest.mark.parametrize("path", sorted(HOST_ENTRY_POINTS))
def test_host_entry_point_compiles(path: Path) -> None:
    compile(path.read_text(encoding="utf-8"), str(path), "exec")


@pytest.mark.parametrize("relative_path", EXAMPLE_PROGRAMS)
def test_example_is_accepted_by_generated_program_validator(relative_path: str) -> None:
    source = Path(relative_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=relative_path, mode="exec")

    _ProgramValidator().visit(tree)
