"""Typed task discovery for the S2 tabletop workstation suites (scene_v6c / iw006).

A suite is a frozen layout manifest shipped with the simulator checkout:
``front45_20`` (20 development layouts, front-facing spindle aperture), ``development``
(20 layouts, +/-90 deg aperture, rear faces allowed) and ``fresh100`` (100 held-out
layouts). One case = one task: the same pick -> rotary seat -> re-grasp -> spindle insert
skill at a different desk layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Mapping

DEFAULT_SUITE = "front45_20"
DEFAULT_TASK_NAME = "s2_tabletop_insert"
TASK_LANGUAGE = (
    "Pick the metal disk off the table, seat it flat on the rotary turntable, pick it up "
    "again, insert it horizontally onto the spindle seat, and release it."
)
CAMERA_NAMES = ("s2_head_rgbd", "s2_wrist_d405")
SUITE_MANIFESTS = {
    "front45_20": "front45_20.json",
    "development": "development.json",
    "fresh100": "fresh100.json",
    "fixed_robot_v7_12": "fixed_robot_v7_12.json",
    "fixed_robot_v7_success4": "fixed_robot_v7_success4.json",
}
FIXED_BASE_SUITES = frozenset({"fixed_robot_v7_12", "fixed_robot_v7_success4"})
DEFAULT_HORIZON = 1500


class TabletopS2RegistryError(ValueError):
    """Raised when a tabletop suite or task reference is invalid."""


def tabletop_root() -> Path:
    """Directory of the Fenglong_EdenSim checkout (override: CAP_HARNESS_TABLETOP_S2_ROOT)."""
    override = os.environ.get("CAP_HARNESS_TABLETOP_S2_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[3] / "third_party" / "Fenglong_EdenSim"


def scene_path(root: Path | None = None) -> Path:
    return (root or tabletop_root()) / "tabletop_s2" / "scene" / "station.xml"


@dataclass(frozen=True, slots=True)
class TabletopS2TaskMetadata:
    task_name: str
    environment: str
    language: str
    suite: str
    task_id: int
    case: Mapping[str, Any] = field(default_factory=dict)
    robots: tuple[str, ...] = ("CruzrS2",)
    camera_names: tuple[str, ...] = CAMERA_NAMES
    family: str = "tabletop_s2"
    horizon: int | None = DEFAULT_HORIZON
    fixed_base: bool = False
    manifest_meta: Mapping[str, Any] = field(default_factory=dict)

    @property
    def suite_name(self) -> str:
        return self.suite

    @property
    def task_ref(self) -> str:
        return f"{self.suite}:{self.task_id}"

    @property
    def arms(self) -> tuple[str, ...]:
        return ("primary",)

    def to_manifest_record(self) -> dict[str, Any]:
        return {
            "arms": list(self.arms),
            "camera_names": list(self.camera_names),
            "environment": self.environment,
            "family": self.family,
            "horizon": self.horizon,
            "language": self.language,
            "robots": list(self.robots),
            "suite_name": self.suite_name,
            "task_id": self.task_id,
            "task_name": self.task_name,
            "case_id": int(self.case.get("id", self.task_id)),
            "fixed_base": bool(self.fixed_base),
        }


class TabletopS2TaskRegistry:
    """Resolve ``("suite", task_id)`` against the simulator's frozen layout manifests."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else tabletop_root()
        self._manifests: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}

    def suites(self) -> tuple[str, ...]:
        return tuple(SUITE_MANIFESTS)

    def _manifest(self, suite: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if suite not in SUITE_MANIFESTS:
            raise TabletopS2RegistryError(
                f"unknown tabletop_s2 suite {suite!r}; expected one of {sorted(SUITE_MANIFESTS)}"
            )
        if suite not in self._manifests:
            path = self.root / "tabletop_s2" / "layouts" / SUITE_MANIFESTS[suite]
            if not path.is_file():
                raise TabletopS2RegistryError(f"layout manifest not found: {path}")
            data = json.loads(path.read_text())
            cases = list(data["cases"])
            meta = {k: v for k, v in data.items() if k != "cases"}
            self._manifests[suite] = (cases, meta)
        return self._manifests[suite]

    def resolve(self, suite: str, task_id: int) -> TabletopS2TaskMetadata:
        cases, manifest_meta = self._manifest(str(suite))
        try:
            index = int(task_id)
        except (TypeError, ValueError) as exc:
            raise TabletopS2RegistryError(f"task_id must be an integer: {task_id!r}") from exc
        case = next((c for c in cases if int(c.get("id", -1)) == index), None)
        if case is None:
            raise TabletopS2RegistryError(
                f"task {suite}:{index} not found; the suite has {len(cases)} cases"
            )
        fixed_base = str(suite) in FIXED_BASE_SUITES or bool(manifest_meta.get("fixed_base"))
        return TabletopS2TaskMetadata(
            task_name=DEFAULT_TASK_NAME,
            environment="S2TabletopInsert",
            language=TASK_LANGUAGE,
            suite=str(suite),
            task_id=index,
            case=case,
            fixed_base=fixed_base,
            manifest_meta=manifest_meta,
        )
