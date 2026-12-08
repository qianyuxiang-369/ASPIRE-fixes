"""Static task discovery for RoboDojo benchmark tasks (zero Isaac Sim imports)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3] / "third_party" / "RoboDojo"

ALL_SUITE = "all"
STANDARD_VARIANT = "standard"
RANDOM_VARIANT = "random"
TASK_INDEX_FILENAME = "_task.yml"
DEFAULT_ROBOT_CONFIG = "dual_x5"
COMPETITION_ROBOT_CONFIG = "dual_x5_and_franka_competition"

# Canonical capability groups from https://robodojo-benchmark.com/doc/sim-tasks/
# (mirrors scripts/internal/task_inventory.py). Names keep the upstream file
# casing: play_Xylophone, push_T, and swap_T are not snake_cased.
DIMENSION_TASKS: dict[str, tuple[str, ...]] = {
    "generalization": (
        "stack_bowls",
        "push_T",
        "pack_objects_into_box",
        "fold_clothes",
        "hang_mugs",
        "sweep_blocks",
        "pour_liquid_into_cup",
        "make_toast",
        "arrange_largest_number",
        "sort_nesting_dolls_by_size",
        "store_laptop_and_headphones",
        "stack_blocks",
    ),
    "memory": (
        "cover_blocks",
        "match_and_pick_from_conveyor",
        "swap_blocks",
        "swap_T",
        "press_by_number",
        "imitate_sorting_sequence",
    ),
    "precision": (
        "fasten_screws",
        "plug_in_charger",
        "insert_tubes",
        "pour_balls_into_vase",
        "play_Xylophone",
        "deposit_coin",
        "insert_key",
        "build_tower",
    ),
    "long-horizon": (
        "fill_pen_holder",
        "classify_objects",
        "put_bottles_into_dustbin",
        "play_tic_tac_toe",
        "fill_egg_holder",
        "organize_table",
        "make_kong",
        "play_stacking_toy",
    ),
    "open": (
        "align_blocks",
        "general_pickup",
        "solve_equation",
        "stack_blocks_by_language",
        "classify_objects_by_language",
        "pick_from_conveyor_by_image",
        "store_tools_in_toolbox",
        "pour_by_language",
    ),
}

DIMENSION_ALIASES: dict[str, str] = {
    "gen": "generalization",
    "generalisation": "generalization",
    "mem": "memory",
    "long": "long-horizon",
    "long_horizon": "long-horizon",
    "longhorizon": "long-horizon",
    "open-ended": "open",
    "open_ended": "open",
    "openended": "open",
}

DEFAULT_COMMON_SETTINGS: dict[str, Any] = {
    "data_source": "datagen",
    "scene_config": "default",
    "robot_config": DEFAULT_ROBOT_CONFIG,
    "camera_config": "camera_config",
    "render_interval": 10,
    "robot_self_collision": True,
    "eval_nums": 50,
}


class RoboDojoRegistryError(ValueError):
    """Raised when a RoboDojo task or suite reference is invalid."""


@dataclass(frozen=True, slots=True)
class RoboDojoTaskMetadata:
    task_name: str
    dimension: str
    variant: str
    task_id: int
    language: str = ""
    family: str = "robodojo"
    robot_config: str = DEFAULT_ROBOT_CONFIG
    scene_config: str = "default"
    camera_config: str = "camera_config"
    data_source: str = "datagen"
    robot_self_collision: bool = True
    render_interval: int = 10
    eval_nums: int = 50
    arms: tuple[str, ...] = ("primary", "secondary")

    def __post_init__(self) -> None:
        if self.variant not in (STANDARD_VARIANT, RANDOM_VARIANT):
            raise RoboDojoRegistryError(f"unknown RoboDojo variant {self.variant!r}")

    @property
    def suite_name(self) -> str:
        return self.dimension

    @property
    def task_ref(self) -> str:
        return f"{self.suite_name}:{self.task_id}"

    @property
    def class_name(self) -> str:
        """Task modules export a class named exactly after the file stem."""
        return self.task_name

    @property
    def config_filename(self) -> str:
        return f"{self.task_name}.yml"

    def to_manifest_record(self) -> dict[str, Any]:
        return {
            "arms": list(self.arms),
            "camera_config": self.camera_config,
            "class_name": self.class_name,
            "data_source": self.data_source,
            "dimension": self.dimension,
            "eval_nums": self.eval_nums,
            "family": self.family,
            "language": self.language,
            "render_interval": self.render_interval,
            "robot_config": self.robot_config,
            "robot_self_collision": self.robot_self_collision,
            "scene_config": self.scene_config,
            "suite_name": self.suite_name,
            "task_id": self.task_id,
            "task_name": self.task_name,
            "task_ref": self.task_ref,
            "variant": self.variant,
        }


def normalize_dimension(name: str) -> str:
    key = str(name).strip().lower()
    resolved = DIMENSION_ALIASES.get(key, key)
    if resolved not in DIMENSION_TASKS:
        choices = ", ".join([*DIMENSION_TASKS, ALL_SUITE])
        raise RoboDojoRegistryError(
            f"unknown RoboDojo dimension {name!r}; expected one of: {choices}"
        )
    return resolved


def load_task_index(repo_root: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Return ``(common, tasks)`` from ``task/RoboDojo/config/_task.yml``."""
    index_path = Path(repo_root) / "task" / "RoboDojo" / "config" / TASK_INDEX_FILENAME
    if not index_path.is_file():
        raise RoboDojoRegistryError(f"RoboDojo task index not found: {index_path}")
    with index_path.open(encoding="utf-8") as handle:
        index = yaml.safe_load(handle) or {}
    common = dict(index.get("common") or {})
    tasks = dict(index.get("tasks") or {})
    return common, tasks


def scan_runnable_tasks(repo_root: Path) -> tuple[str, ...]:
    """List tasks whose module exports a class named after the file and whose
    task yaml exists. Pure ``ast`` parsing: importing nothing from Isaac.
    """
    repo_root = Path(repo_root)
    tasks_dir = repo_root / "task" / "RoboDojo" / "tasks"
    config_dir = repo_root / "task" / "RoboDojo" / "config"
    if not tasks_dir.is_dir():
        raise RoboDojoRegistryError(f"RoboDojo tasks directory not found: {tasks_dir}")
    runnable: list[str] = []
    for module_path in sorted(tasks_dir.glob("*.py")):
        if module_path.name == "__init__.py":
            continue
        name = module_path.stem
        try:
            tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
        except SyntaxError as exc:  # pragma: no cover - upstream corruption guard
            raise RoboDojoRegistryError(f"cannot parse RoboDojo task {name}: {exc}") from exc
        classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
        if name not in classes:
            continue
        if not (config_dir / f"{name}.yml").is_file():
            continue
        runnable.append(name)
    return tuple(runnable)


def _dimension_for_task(name: str) -> str:
    base_name = name.removesuffix("_random")
    for dimension, tasks in DIMENSION_TASKS.items():
        if base_name in tasks:
            return dimension
    raise RoboDojoRegistryError(
        f"RoboDojo task {name!r} is runnable but missing from every capability dimension"
    )


def _settings_for(task_name: str, common: dict[str, Any], tasks: dict[str, Any]) -> dict[str, Any]:
    merged = dict(DEFAULT_COMMON_SETTINGS)
    merged.update({key: value for key, value in common.items() if key in merged})
    merged.update(
        {key: value for key, value in (tasks.get(task_name) or {}).items() if key in merged}
    )
    return merged


def build_robodojo_tasks(repo_root: Path = REPO_ROOT) -> tuple[RoboDojoTaskMetadata, ...]:
    common, tasks = load_task_index(Path(repo_root))
    runnable = scan_runnable_tasks(Path(repo_root))
    grouped: dict[str, list[RoboDojoTaskMetadata]] = {name: [] for name in DIMENSION_TASKS}
    for task_name in runnable:
        dimension = _dimension_for_task(task_name)
        settings = _settings_for(task_name, common, tasks)
        grouped[dimension].append(
            RoboDojoTaskMetadata(
                task_name=task_name,
                dimension=dimension,
                variant=RANDOM_VARIANT if task_name.endswith("_random") else STANDARD_VARIANT,
                task_id=0,
                language=f"Complete the RoboDojo task {task_name}.",
                robot_config=str(settings["robot_config"]),
                scene_config=str(settings["scene_config"]),
                camera_config=str(settings["camera_config"]),
                data_source=str(settings["data_source"]),
                robot_self_collision=bool(settings["robot_self_collision"]),
                render_interval=int(settings["render_interval"]),
                eval_nums=int(settings["eval_nums"]),
            )
        )
    ordered: list[RoboDojoTaskMetadata] = []
    for dimension in DIMENSION_TASKS:
        entries = sorted(grouped[dimension], key=lambda item: item.task_name)
        for task_id, entry in enumerate(entries):
            ordered.append(
                RoboDojoTaskMetadata(
                    task_name=entry.task_name,
                    dimension=entry.dimension,
                    variant=entry.variant,
                    task_id=task_id,
                    language=entry.language,
                    family=entry.family,
                    robot_config=entry.robot_config,
                    scene_config=entry.scene_config,
                    camera_config=entry.camera_config,
                    data_source=entry.data_source,
                    robot_self_collision=entry.robot_self_collision,
                    render_interval=entry.render_interval,
                    eval_nums=entry.eval_nums,
                )
            )
    return tuple(ordered)


class RoboDojoTaskRegistry:
    """Resolve RoboDojo capability dimensions or task names.

    Suites are the five capability dimensions (``generalization``, ``memory``,
    ``precision``, ``long-horizon``, ``open``) plus ``all``; ``*_random``
    variants inherit their base task's dimension and share the suite index
    space with it.
    """

    def __init__(
        self,
        tasks: tuple[RoboDojoTaskMetadata, ...] | None = None,
        *,
        repo_root: Path = REPO_ROOT,
    ) -> None:
        self._tasks = build_robodojo_tasks(Path(repo_root)) if tasks is None else tuple(tasks)
        self._suites: dict[str, tuple[RoboDojoTaskMetadata, ...]] = {}
        for dimension in DIMENSION_TASKS:
            entries = tuple(
                sorted(
                    (task for task in self._tasks if task.dimension == dimension),
                    key=lambda item: item.task_id,
                )
            )
            if entries:
                self._suites[dimension] = entries
        self._all_tasks: tuple[RoboDojoTaskMetadata, ...] = tuple(
            task for dimension in DIMENSION_TASKS for task in self._suites.get(dimension, ())
        )
        self._by_name: dict[str, RoboDojoTaskMetadata] = {}
        for task in self._all_tasks:
            self._by_name[task.task_name.lower()] = task

    @property
    def available_suites(self) -> tuple[str, ...]:
        return (*self._suites, ALL_SUITE)

    @property
    def available_tasks(self) -> tuple[str, ...]:
        return tuple(task.task_name for task in self._all_tasks)

    @property
    def tasks(self) -> tuple[RoboDojoTaskMetadata, ...]:
        return self._all_tasks

    def enumerate_tasks(
        self, suite: str | None = None
    ) -> tuple[RoboDojoTaskMetadata, ...]:
        if suite is None:
            return self._all_tasks
        key = str(suite).strip()
        if key.lower() == ALL_SUITE:
            return self._all_tasks
        dimension = normalize_dimension(key)
        if dimension not in self._suites:
            raise RoboDojoRegistryError(
                f"RoboDojo dimension {dimension!r} has no runnable tasks; "
                f"available: {', '.join(self.available_suites)}"
            )
        return self._suites[dimension]

    def resolve(
        self,
        task_ref: str | tuple[str, int] | RoboDojoTaskMetadata,
        task_id: int | None = None,
    ) -> RoboDojoTaskMetadata:
        if isinstance(task_ref, RoboDojoTaskMetadata):
            if task_id is not None and int(task_id) != task_ref.task_id:
                raise RoboDojoRegistryError("conflicting RoboDojo task ids")
            return task_ref
        if isinstance(task_ref, tuple):
            if len(task_ref) != 2:
                raise RoboDojoRegistryError("task tuple must contain (suite, task_id)")
            suite_or_name, tuple_id = task_ref
            if task_id is not None and int(task_id) != int(tuple_id):
                raise RoboDojoRegistryError("conflicting RoboDojo task ids")
            task_id = int(tuple_id)
        else:
            suite_or_name = str(task_ref).strip()
            if ":" in suite_or_name:
                suite_or_name, encoded_id = suite_or_name.rsplit(":", 1)
                if task_id is not None and int(task_id) != int(encoded_id):
                    raise RoboDojoRegistryError("conflicting RoboDojo task ids")
                task_id = int(encoded_id)

        key = str(suite_or_name).strip()
        if key.lower() == ALL_SUITE or key.lower() in DIMENSION_ALIASES or key.lower() in {
            name.lower() for name in DIMENSION_TASKS
        }:
            entries = self.enumerate_tasks(key)
            resolved_id = 0 if task_id is None else int(task_id)
            if resolved_id < 0 or resolved_id >= len(entries):
                raise RoboDojoRegistryError(
                    f"task_id {resolved_id} out of range for suite {key!r} (0..{len(entries) - 1})"
                )
            return entries[resolved_id]

        lookup = key.lower()
        if lookup in self._by_name:
            entry = self._by_name[lookup]
            if task_id is not None and int(task_id) not in (0, entry.task_id):
                raise RoboDojoRegistryError(
                    f"task {key!r} lives in suite {entry.suite_name!r}; use "
                    f"{entry.suite_name}:{entry.task_id}, task_id={task_id}"
                )
            return entry
        raise RoboDojoRegistryError(
            f"unknown RoboDojo suite or task {key!r}; "
            f"suites: {', '.join(self.available_suites)}"
        )


__all__ = [
    "ALL_SUITE",
    "COMPETITION_ROBOT_CONFIG",
    "DIMENSION_ALIASES",
    "DIMENSION_TASKS",
    "RANDOM_VARIANT",
    "REPO_ROOT",
    "STANDARD_VARIANT",
    "RoboDojoRegistryError",
    "RoboDojoTaskMetadata",
    "RoboDojoTaskRegistry",
    "build_robodojo_tasks",
    "load_task_index",
    "normalize_dimension",
    "scan_runnable_tasks",
]
