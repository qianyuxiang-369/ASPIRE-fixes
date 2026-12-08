"""Typed task discovery for RoboCasa365 kitchen suites and tasks."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


class RoboCasa365RegistryError(ValueError):
    """Raised when a RoboCasa365 task or suite reference is invalid."""


def _camel_to_snake(name: str) -> str:
    step1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", step1).lower()


_CAMERA_NAMES = (
    "robot0_agentview_center",
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)


@dataclass(frozen=True, slots=True)
class RoboCasa365TaskMetadata:
    task_name: str
    environment: str
    language: str
    suite: str = "atomic_seen"
    task_id: int = 0
    robots: tuple[str, ...] = ("PandaOmron",)
    camera_names: tuple[str, ...] = _CAMERA_NAMES
    family: str = "robocasa365"
    horizon: int | None = None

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
            "task_ref": self.task_ref,
        }


def _make_tasks(
    suite: str, entries: tuple[tuple[str, str, int], ...]
) -> tuple[RoboCasa365TaskMetadata, ...]:
    return tuple(
        RoboCasa365TaskMetadata(
            task_name=_camel_to_snake(env_name),
            environment=env_name,
            language=language,
            suite=suite,
            task_id=index,
            horizon=horizon,
        )
        for index, (env_name, language, horizon) in enumerate(entries)
    )


_ATOMIC_SEEN_SPECS: tuple[tuple[str, str, int], ...] = (
    ("CloseBlenderLid", "Close the blender lid.", 600),
    ("CloseFridge", "Close the fridge door.", 600),
    ("CloseToasterOvenDoor", "Close the toaster oven door.", 300),
    ("CoffeeSetupMug", "Place the mug under the coffee machine dispenser.", 400),
    ("NavigateKitchen", "Navigate to the target fixture in the kitchen.", 300),
    ("OpenCabinet", "Open the cabinet door.", 700),
    ("OpenDrawer", "Open the drawer.", 500),
    ("OpenStandMixerHead", "Open the stand mixer head.", 300),
    ("PickPlaceCounterToCabinet", "Pick the object from the counter and place it in the cabinet.", 500),
    ("PickPlaceCounterToStove", "Pick the object from the counter and place it on the stove.", 400),
    ("PickPlaceDrawerToCounter", "Pick the object from the drawer and place it on the counter.", 500),
    ("PickPlaceSinkToCounter", "Pick the object from the sink and place it on the counter.", 600),
    ("PickPlaceToasterToCounter", "Pick the object from the toaster and place it on the counter.", 400),
    ("SlideDishwasherRack", "Slide the dishwasher rack.", 300),
    ("TurnOffStove", "Turn off the stove burner.", 500),
    ("TurnOnElectricKettle", "Turn on the electric kettle.", 300),
    ("TurnOnMicrowave", "Turn on the microwave.", 300),
    ("TurnOnSinkFaucet", "Turn on the sink faucet.", 400),
)

_COMPOSITE_SEEN_SPECS: tuple[tuple[str, str, int], ...] = (
    ("DeliverStraw", "Pick and place the straw into the cup on the counter.", 1700),
    ("GetToastedBread", "Get the toasted bread from the toaster onto a plate.", 2000),
    ("KettleBoiling", "Fill or place the kettle on the stove and turn it on.", 1000),
    ("LoadDishwasher", "Load the dish into the dishwasher.", 1200),
    ("PackIdenticalLunches", "Pack the lunch items.", 2600),
    ("PreSoakPan", "Place the pan in the sink and turn on the faucet.", 1600),
    ("PrepareCoffee", "Place a mug and start the coffee machine.", 1200),
    ("RinseSinkBasin", "Turn on the sink faucet to rinse the basin.", 900),
    ("ScrubCuttingBoard", "Use the sponge to scrub the cutting board.", 800),
    ("SearingMeat", "Place the meat in the pan on the stove and turn on the burner.", 2900),
    ("SetUpCuttingStation", "Arrange items on the cutting board.", 1600),
    ("StackBowlsCabinet", "Stack the bowls and place them in the cabinet.", 1400),
    ("SteamInMicrowave", "Place the item in the microwave and start it.", 1400),
    ("StirVegetables", "Stir the vegetables in the pan on the stove.", 1600),
    ("StoreLeftoversInBowl", "Place leftover food into the bowl.", 1700),
    ("WashLettuce", "Wash the lettuce in the sink.", 1100),
)

ATOMIC_SEEN_TASKS = _make_tasks("atomic_seen", _ATOMIC_SEEN_SPECS)
COMPOSITE_SEEN_TASKS = _make_tasks("composite_seen", _COMPOSITE_SEEN_SPECS)
ROBOCASA365_TASKS: tuple[RoboCasa365TaskMetadata, ...] = ATOMIC_SEEN_TASKS + COMPOSITE_SEEN_TASKS


class RoboCasa365TaskRegistry:
    """Resolve RoboCasa365 suites (`atomic_seen`, `composite_seen`) or task names."""

    def __init__(self, tasks: tuple[RoboCasa365TaskMetadata, ...] = ROBOCASA365_TASKS) -> None:
        self._suites: dict[str, tuple[RoboCasa365TaskMetadata, ...]] = {}
        self._by_name: dict[str, RoboCasa365TaskMetadata] = {}
        grouped: dict[str, list[RoboCasa365TaskMetadata]] = {}
        for task in tasks:
            grouped.setdefault(task.suite, []).append(task)
            self._by_name[task.task_name] = task
            self._by_name[task.environment.lower()] = task
        for suite, entries in grouped.items():
            self._suites[suite] = tuple(sorted(entries, key=lambda item: item.task_id))

    @property
    def available_suites(self) -> tuple[str, ...]:
        return tuple(self._suites)

    @property
    def available_tasks(self) -> tuple[str, ...]:
        return tuple(task.task_name for task in ROBOCASA365_TASKS)

    def enumerate_tasks(self, suite: str | None = None) -> tuple[RoboCasa365TaskMetadata, ...]:
        if suite is None:
            return tuple(task for entries in self._suites.values() for task in entries)
        if suite in self._suites:
            return self._suites[suite]
        raise RoboCasa365RegistryError(
            f"unknown RoboCasa365 suite {suite!r}; available: {', '.join(self._suites)}"
        )

    def resolve(
        self, task_ref: str | tuple[str, int] | RoboCasa365TaskMetadata, task_id: int | None = None
    ) -> RoboCasa365TaskMetadata:
        if isinstance(task_ref, RoboCasa365TaskMetadata):
            return task_ref
        if isinstance(task_ref, tuple):
            if len(task_ref) != 2:
                raise RoboCasa365RegistryError("task tuple must contain (suite, task_id)")
            suite_or_name, tuple_id = task_ref
            if task_id is not None and int(task_id) != int(tuple_id):
                raise RoboCasa365RegistryError("conflicting RoboCasa365 task ids")
            task_id = int(tuple_id)
        else:
            suite_or_name = str(task_ref).strip()
            if ":" in suite_or_name:
                suite_or_name, encoded_id = suite_or_name.rsplit(":", 1)
                if task_id is not None and int(task_id) != int(encoded_id):
                    raise RoboCasa365RegistryError("conflicting RoboCasa365 task ids")
                task_id = int(encoded_id)

        if suite_or_name in self._suites:
            entries = self._suites[suite_or_name]
            resolved_id = 0 if task_id is None else int(task_id)
            if resolved_id < 0 or resolved_id >= len(entries):
                raise RoboCasa365RegistryError(
                    f"task_id {resolved_id} out of range for suite {suite_or_name!r} "
                    f"(0..{len(entries) - 1})"
                )
            return entries[resolved_id]

        lookup = suite_or_name.lower()
        if lookup in self._by_name:
            entry = self._by_name[lookup]
            if task_id is not None and int(task_id) not in (0, entry.task_id):
                raise RoboCasa365RegistryError(
                    f"task {suite_or_name!r} requires task_id=0 or {entry.task_id}, got {task_id}"
                )
            return entry

        # Allow any RoboCasa365 registered environment class dynamically by name.
        try:
            from robocasa.environments.kitchen.kitchen import REGISTERED_KITCHEN_ENVS
            from robocasa.utils.dataset_registry import (
                ATOMIC_TASK_DATASETS,
                COMPOSITE_TASK_DATASETS,
            )
        except Exception as exc:
            raise RoboCasa365RegistryError(
                f"unknown RoboCasa365 suite or task {suite_or_name!r}"
            ) from exc

        for env_name in REGISTERED_KITCHEN_ENVS:
            if env_name.lower() == lookup or _camel_to_snake(env_name) == lookup:
                ds_cfg = ATOMIC_TASK_DATASETS.get(env_name) or COMPOSITE_TASK_DATASETS.get(env_name)
                horizon = int(ds_cfg["horizon"]) if ds_cfg and ds_cfg.get("horizon") else None
                return RoboCasa365TaskMetadata(
                    task_name=_camel_to_snake(env_name),
                    environment=env_name,
                    language=f"Complete the RoboCasa365 task {env_name}.",
                    suite=_camel_to_snake(env_name),
                    task_id=0 if task_id is None else int(task_id),
                    horizon=horizon,
                )

        raise RoboCasa365RegistryError(
            f"unknown RoboCasa365 suite or task {suite_or_name!r}"
        )


__all__ = [
    "ATOMIC_SEEN_TASKS",
    "COMPOSITE_SEEN_TASKS",
    "ROBOCASA365_TASKS",
    "RoboCasa365RegistryError",
    "RoboCasa365TaskMetadata",
    "RoboCasa365TaskRegistry",
]
