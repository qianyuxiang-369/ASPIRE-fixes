"""End-to-end ``run_program`` wiring for the RoboDojo benchmark (no simulator)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from cap_harness.artifacts import RunTiming
import cap_harness.robodojo.adapter as robodojo_adapter_module
import cap_harness.robodojo.registry as robodojo_registry_module
import cap_harness.run as run_module
from cap_harness.runtime import ProgramExecutionResult


class _Recorder:
    instances: ClassVar[list[_Recorder]] = []

    def __init__(self, **kwargs) -> None:
        self.root = Path(kwargs["output_root"]) / "run"
        (self.root / "logs").mkdir(parents=True, exist_ok=True)
        self.timing = RunTiming()
        self.events: list[str] = []
        self.finalize_kwargs = None
        self.frequency = None
        self.terminal_reason = None
        self.terminated = False
        self.truncated = False
        self.providers = kwargs.get("providers")
        self.instances.append(self)

    def save_program(self, path: Path) -> None:
        del path

    def import_model_trace(self, path: Path | None) -> None:
        del path

    def save_protocol_evidence(self, evidence) -> None:
        del evidence

    def finalize(self, **kwargs) -> None:
        self.events.append("finalize")
        self.finalize_kwargs = kwargs

    def close_incomplete(self, error: BaseException, **kwargs) -> None:
        raise AssertionError(f"unexpected incomplete run: {error!r}, {kwargs!r}")


class _Planner:
    pass


class _Adapter:
    instances: ClassVar[list[_Adapter]] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.events: list[str] = []
        self.closed = False
        self.control_frequency = 25.0
        self.control_period_s = 0.04
        self.success_observed_step = None
        self.instances.append(self)

    def reset(self, metadata, seed: int) -> None:
        self.metadata = metadata
        self.seed = seed

    def planner(self) -> _Planner:
        self.events.append("planner")
        return _Planner()

    def check_success(self) -> bool:
        return False

    def close(self) -> None:
        self.closed = True
        self.events.append("close")
        # Share the recorder's event stream so the test can prove close happened
        # after artifact finalization (_CLOSE_AFTER_RECORDING ordering).
        if _Recorder.instances:
            _Recorder.instances[-1].events.append("close")


def _patch(monkeypatch, execution):
    metadata = SimpleNamespace(suite_name="generalization", task_id=0, task_name="stack_bowls")
    monkeypatch.setattr(
        robodojo_registry_module,
        "RoboDojoTaskRegistry",
        lambda: SimpleNamespace(resolve=lambda *args: metadata),
    )
    monkeypatch.setattr(robodojo_adapter_module, "RoboDojoAdapter", _Adapter)
    monkeypatch.setattr(run_module, "RunRecorder", _Recorder)
    monkeypatch.setattr(run_module, "Sam3Provider", lambda **kwargs: object())
    monkeypatch.setattr(run_module, "ContactGraspNetProvider", lambda: object())
    monkeypatch.setattr(run_module, "TracedProvider", lambda provider, *args: provider)
    captured: dict = {}

    def fake_api(adapter, **kwargs):
        captured["adapter"] = adapter
        captured["kwargs"] = kwargs
        return SimpleNamespace(register_tools=lambda registry: registry)

    monkeypatch.setattr(run_module, "CapApi", fake_api)
    monkeypatch.setattr(run_module, "ToolRegistry", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        run_module,
        "ProgramExecutor",
        lambda *args, **kwargs: SimpleNamespace(
            execute_program=lambda source: execution(source)
        ),
    )
    return captured


def test_run_program_wires_robodojo_in_process_planner_and_close_order(
    tmp_path: Path, monkeypatch
) -> None:
    _Recorder.instances.clear()
    _Adapter.instances.clear()
    captured = _patch(
        monkeypatch,
        lambda source: ProgramExecutionResult(ok=True, result=None, stdout="ok", calls=()),
    )
    program = tmp_path / "policy.py"
    program.write_text("result = 1", encoding="utf-8")

    outcome = run_module.run_program(
        benchmark="robodojo",
        suite="stack_bowls",
        task_id=0,
        seed=3,
        program_path=program,
        output_root=tmp_path / "outputs",
        max_steps=50,
    )
    adapter = _Adapter.instances[-1]
    recorder = _Recorder.instances[-1]

    # Shared run kwargs reach the adapter constructor without a TypeError.
    assert adapter.kwargs["camera_width"] == 800
    assert adapter.kwargs["camera_height"] == 512
    assert adapter.kwargs["horizon"] == 50
    assert adapter.kwargs["run_observer"] is recorder
    assert "registry" in adapter.kwargs
    assert adapter.seed == 3

    # In-process cuRobo v2 planner serves every motion capability; head cam default.
    assert adapter.events == ["planner", "close"]
    assert captured["kwargs"]["default_camera"] == "cam_head"
    assert set(captured["kwargs"]["ik_providers"]) == {"curobo"}
    assert set(captured["kwargs"]["integrated_pose_planning_providers"]) == {
        "curobo-integrated"
    }
    assert captured["kwargs"]["default_motion_strategy"].pose_planner == (
        "curobo-integrated"
    )
    assert recorder.frequency == 25.0
    assert outcome.program_ok is True

    # Isaac Sim embodiment: simulator outlives artifact finalization, then closes.
    assert recorder.events == ["finalize", "close"]
    assert adapter.closed is True
    assert adapter.events == ["planner", "close"]


def test_run_program_rejects_unknown_benchmark(tmp_path: Path) -> None:
    program = tmp_path / "policy.py"
    program.write_text("result = 1", encoding="utf-8")
    with pytest.raises(ValueError):
        run_module.run_program(
            benchmark="robodojo-not-a-benchmark",
            suite="stack_bowls",
            task_id=0,
            seed=0,
            program_path=program,
            output_root=tmp_path / "outputs",
        )
