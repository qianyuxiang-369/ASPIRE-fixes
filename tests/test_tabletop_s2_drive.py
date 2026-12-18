from collections import Counter
import importlib.util
import json
from pathlib import Path
import signal
import sys
from textwrap import dedent
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "runs/auto_tabletop_s2_dev_smoke"


@pytest.fixture
def driver():
    path = RUN_ROOT / "drive.py"
    spec = importlib.util.spec_from_file_location("stage_c_test_driver", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


def test_stage_c_model_messages_exclude_raw_evidence(driver):
    result = {
        "case": 0, "stdout_tail": "HIDDEN_STDOUT", "tool_failures": ["ik_failed"],
        "policy_stage": "pregrasp_failed",
        "tool_failure_details": [
            {"tool": "localize_object", "code": "point_cloud_failed",
             "reason": "mask_has_no_valid_depth", "count": 6, "raw": "HIDDEN_RAW"},
            {"tool": "localize_object", "code": "point_cloud_failed", "reason": "HIDDEN_REASON", "count": 1},
        ],
        "outcome": {"program_ok": True, "task_success": False, "error": "HIDDEN_ERROR"},
        "diagnostics": {
            "pick_lift_ok": True, "pick_lift_m": 0.123456789,
            "rotary_evidence": {"pose_in_fit_face": "HIDDEN_ROTARY"},
            "spindle_evidence": {"pose": "HIDDEN_SPINDLE"},
            "replicate": {"placement_mm": "HIDDEN_PLACEMENT"},
        },
    }
    messages = driver.messages_for("v02", [{"program": "result = False", "records": [result]}])
    prompt = str(messages)
    assert not any(key in prompt for key in ("HIDDEN_", "0.123456789", "pose_in_fit_face"))
    assert "ik_failed" in prompt and "seed_joints" in prompt and "move_line_10dof" in prompt
    assert "pregrasp_failed" in prompt and "mask_has_no_valid_depth" in prompt
    assert "go_home(" not in prompt
    assert driver.BUILTINS in messages[0]["content"]
    assert driver.stage_row(result)["pick_lift_ok"]
    for invalid in ("", "from os import environ", "result ="):
        with pytest.raises((ValueError, SyntaxError)):
            driver.validated_program(invalid)


@pytest.mark.parametrize("name", ["isinstance", "hasattr", "getattr", "callable", "go_home"])
def test_stage_c_names_are_rejected_with_line(driver, name):
    with pytest.raises(ValueError, match=rf"line 2, {name}: unavailable"):
        driver.validated_program(f"result = False\n{name}(1, 2)\n")


@pytest.mark.parametrize(("source", "message"), [
    ("try:\n    result = 1\nexcept Exception:\n    pass", "line 3, except: broad"),
    ("try:\n    result = 1\nexcept (ValueError, Exception):\n    result = False", "line 3, except: broad"),
    ("try:\n    result = 1\nexcept:\n    pass", "line 3, except: broad"),
    ("local = 1\n_hidden = local", "line 2, _hidden: private"),
    ("def _hidden():\n    return 1", "line 1, _hidden: function names"),
])
def test_stage_c_rule_diagnostics(driver, source, message):
    with pytest.raises(ValueError, match=message):
        driver.validated_program(source)


def test_typed_prompt_example_runs_in_unmodified_sandbox(driver):
    from cap_harness.contracts import LocalizationResult, ObjectGeometry, Pose
    from cap_harness.registry import ToolRegistry
    from cap_harness.runtime import ProgramExecutor

    def locate(query, *, camera_name, target_frame):
        assert (query, camera_name, target_frame) == ("silver metal disk", "s2_head_rgbd", "base_link")
        pose = Pose([0.5, 0.0, 0.8], [1.0, 0.0, 0.0, 0.0], target_frame)
        return LocalizationResult(ok=True, geometry=ObjectGeometry(pose=pose, extents=[0.1, 0.1, 0.05]))

    registry = ToolRegistry()
    registry.add("localize_object", locate, layer="primitive", capability="perception", public=True)
    sample = driver.SYSTEM_PROMPT.split("Example for public localization:\n")[1]
    result = ProgramExecutor(registry).execute_program(driver.validated_program(dedent(sample)))
    assert result.ok, result.error
    assert result.result == {"ok": True, "stage": "localized"}


def test_retry_uses_exact_error_and_writes_per_request(driver, tmp_path, monkeypatch):
    round_path = tmp_path / "v01"
    round_path.mkdir()
    campaign = driver.Campaign(tmp_path)
    stub_replies = iter(["result = False\ncallable(1)", "result = True"])

    def fake_child(cmd, *, deadline, stdin, record_path):
        return json.dumps({"status": "ok", "content": next(stub_replies)}), 0

    monkeypatch.setattr(campaign, "run_child", fake_child)
    assert campaign.generate("v01", [], messages=[], call_cap=2) == "result = True\n"
    request = json.loads((round_path / "request-02.json").read_text())
    assert "line 2, callable: unavailable" in request["messages"][-1]["content"]
    assert json.loads((round_path / "reply-01.json").read_text())["content"].endswith("callable(1)")
    assert json.loads((round_path / "reply-02.json").read_text())["content"] == "result = True"


def test_parent_records_signal_and_exit_code(driver, tmp_path):
    record = tmp_path / "process.json"
    proc = [sys.executable, "-c", "import os,signal; os.kill(os.getpid(), signal.SIGTERM)"]
    _, exit_code = driver.Campaign(tmp_path).run_child(proc, deadline=5, record_path=record)
    status = json.loads(record.read_text())
    assert exit_code == -signal.SIGTERM
    assert (status["status"], status["returncode"], status["signal"]) == ("exited", -15, 15)


def test_replay_captured_replies_and_v02_traces(driver):
    campaign = RUN_ROOT / "campaign-20261210T032811133620Z"
    if not campaign.is_dir():
        pytest.skip("historical Dev run artifacts are local only")
    replies = list(campaign.glob("v*/reply-*.json"))
    assert len(replies) == 24
    failures = []
    for path in sorted(replies):
        payload = json.loads(path.read_text())
        if payload["status"] == "ok":
            with pytest.raises(driver.ProgramRejected) as exc:
                driver.validated_program(payload["content"])
            failures.append(str(exc.value))
    assert len(failures) == 23
    assert any("begin with _" in result or "private" in result for result in failures)
    assert any("Python syntax" in result for result in failures)
    assert any("empty program" in result for result in failures)
    with pytest.raises(ValueError, match=r"line \d+, isinstance: unavailable"):
        driver.validated_program((campaign / "v02/v02.py").read_text())
    counts = Counter()
    for result in (campaign / "v02").glob("case-*/**/source/program-result.json"):
        _, details, _ = driver.failure_evidence(result.parent.parent)
        for detail in details:
            counts[(detail["tool"], detail["code"], detail["reason"])] += detail["count"]
    assert counts["localize_object", "point_cloud_failed", "mask_has_no_valid_depth"] == 24


def test_campaign_prompt_and_telemetry_allowlist(driver):
    import math

    cold = driver.messages_for("v01", [])[1]["content"]
    for item in ("tabletop_s2.transit_10dof(", "tabletop_s2.move_line_10dof(", "tabletop_s2.look_at(",
                 'wrench["force_N"]', 'wrench["torque_Nm"]', 'wrench["t_s"]',
                 '"frame": "base_link"', "1499", "Re-observe"):
        assert item in cold
    assert "navigate_to_pose" not in cold and "frozen_policy" not in cold
    with pytest.raises(driver.ProgramRejected, match="base navigation"):
        driver.validated_program("result = tabletop_s2.navigate_to_pose(0,0)")
    record = {"case": 1, "control_steps": 83, "step_source": "plant_control_periods",
              "last_successful_action": {"tool": "close_gripper", "control_step": 30, "truth": "LEAK"},
              "first_failed_action": {"tool": "tabletop_s2.transit_10dof", "code": "planning_failed",
                                      "reason": "goal_in_collision", "control_step": 83},
              "safety_event": {"violated": ["contact_ok", "LEAK"], "control_step": 83, "pair": "LEAK"},
              "public_telemetry": {"force_N": [1., 2., 3.], "torque_Nm": [math.nan, 0., 0.],
                                   "jaw_stroke_opening_mm": 0.2, "tcp_position_m": [.4, .5, .9],
                                   "unknown": "LEAK"}}
    emitted = driver.stage_row(record)
    assert emitted["control_steps"] == 83
    assert emitted["first_failed_action"]["reason"] == "goal_in_collision"
    assert emitted["safety_event"] == {"control_step": 83, "violated": ["contact_ok"]}
    assert "torque_Nm" not in emitted["public_telemetry"]
    assert "LEAK" not in json.dumps(emitted)
    assert driver.safe_tool_reason("timeout", {"reason": "planning_timeout"}) == "planning_timeout"
    assert driver.safe_tool_reason("planning_failed", {"reason": "clearance_check_failed"}) == "clearance_check_failed"


class GateFixture:
    def __init__(self, fail_at=None):
        self.native_env = SimpleNamespace(step=1000)
        self.run_observer = SimpleNamespace(step_count=0, terminal_reason=None)
        self._peak_lifter_sum_rad = self._peak_right_park_error_rad = self._base_yaw_delta_rad = 0.0
        self.fail_at = fail_at
        self.contact = 0.0
        self.scorer_invoked = False
        self._rotary_ok = False

    def _advance(self, ticks):
        for _ in range(ticks):
            self.native_env.step += 1
            self._audit_fixed_tick()

    def _audit_fixed_tick(self):
        if self.native_env.step == self.fail_at:
            self.contact = 0.125

    def _station_contact_peak(self):
        return self.contact

    def _base_move_mm(self):
        return 0.0

    def _lift_metrics(self):
        return (0.101, 0.0)

    def check_success(self):
        self.scorer_invoked = True
        self._advance(200)
        return False


def test_casting_retry_reports_public_dimensions_only(driver):
    from cap_harness.contracts import LocalizationResult, ObjectGeometry, Pose

    adapter = GateFixture()
    pose = Pose([0.5, 0, 0.8], [1, 0, 0, 0], "base_link")
    adapter.get_robot_state = lambda: SimpleNamespace(
        end_effector_poses={"primary": pose}, gripper_positions={"primary": 1.0}
    )
    adapter.get_wrist_wrench = lambda: {"force_N": [0] * 3, "torque_Nm": [0] * 3, "t_s": 0.0}
    gate = driver.EpisodeGate(adapter)
    failed = LocalizationResult(ok=False, error=driver.ApiError(
        driver.ErrorCode.PERCEPTION_FAILED, "PRIVATE_MESSAGE",
        details={"reason": "casting_size_mismatch", "extents_m": [5.11859, 2.3, 1.8],
                 "debug": "PRIVATE_FIELD"},
    ))
    located = LocalizationResult(ok=True, geometry=ObjectGeometry(pose, [0.095, 0.102, 0.03]))
    fixture = LocalizationResult(ok=True, geometry=ObjectGeometry(pose, [0.3, 0.2, 0.1]))
    responses = iter([failed, located, fixture])
    locate = gate.wrap("localize_object", lambda query: next(responses))
    locate("casting")
    locate(query="silver metal disk")
    locate("turntable")
    gate.snapshot_telemetry()
    row = driver.stage_row({"case": 0, **gate.record()})
    assert row["first_failed_action"]["reason"] == "casting_size_mismatch"
    assert row["public_telemetry"]["rejected_casting_extents_m"] == [5.1186, 2.3, 1.8]
    assert row["public_telemetry"]["accepted_casting_extents_m"] == [0.102, 0.095, 0.03]
    assert "PRIVATE" not in json.dumps(row)


def test_real_tick_gateway_reserves_scoring_steps_including_nonarm_actions(driver):
    adapter = GateFixture()
    gate = driver.EpisodeGate(adapter)
    gate.install()
    for tool, ticks in (("tabletop_s2.look_at", 150), ("close_gripper", 400),
                        ("tabletop_s2.move_line_10dof", 29230)):
        gate.wrap(tool, lambda: adapter._advance(ticks))()
    assert gate.control_steps == 1489
    with pytest.raises(driver.EpisodeAbort, match="step_limit"):
        gate.wrap("open_gripper", lambda: adapter._advance(40))()
    assert gate.control_steps == 1489
    adapter.check_success()
    assert gate.control_steps == driver.MAX_CONTROL_STEPS == adapter.run_observer.step_count
    assert gate.first_failed["tool"] == "open_gripper"
    assert adapter.scorer_invoked


def test_safety_stops_at_first_bad_2ms_frame_and_skips_settle(driver):
    adapter = GateFixture(fail_at=1003)
    gate = driver.EpisodeGate(adapter)
    gate.install()
    with pytest.raises(driver.EpisodeAbort, match="safety_interlock"):
        gate.wrap("tabletop_s2.transit_10dof", lambda: adapter._advance(100))()
    assert gate.ticks == 3
    assert gate.safety_event == {"control_step": 1, "violated": ["contact_ok"]}
    assert adapter.check_success() is False and not adapter.scorer_invoked and gate.ticks == 3
    assert adapter.success_diagnostics["pick_lift_ok"] is True
    assert adapter.success_diagnostics["spindle"] is None


def test_round_cap_resets_between_versions(driver, tmp_path, monkeypatch):
    campaign = driver.Campaign(tmp_path)
    requests = []

    def reject(*args, stdin, **kwargs):
        requests.append(json.loads(stdin))
        return json.dumps({"status": "ok", "content": "", "finish": "length"}), 0

    monkeypatch.setattr(campaign, "run_child", reject)
    for index, version in enumerate(("v01", "v02"), 1):
        (tmp_path / version).mkdir()
        with pytest.raises(driver.RoundExhausted):
            campaign.generate(version, [], messages=[])
        assert len(requests) == index * driver.MAX_ROUND_CALLS
        assert "token limit" in requests[-1]["request"]["messages"][-1]["content"]
    assert campaign.ast_passes == 0


@pytest.mark.parametrize("label", ["move_above_casting_failed", "pre_grasp_failed", "pre_grasp_unreachable"])
def test_replay_keeps_measured_box_and_normalizes_known_stages(driver, tmp_path, label):
    run = tmp_path / "dev_smoke_4" / "case-00"
    call = run / "trace/calls/call-000003-localize-object"
    call.mkdir(parents=True)
    (run / "source").mkdir()
    (run / "evaluation").mkdir()
    (run / "source/program-result.json").write_text(json.dumps({"result": {"stage": label}}))
    (run / "evaluation/success_diagnostics.json").write_text("{}")
    (run / "outcome.json").write_text("{}")
    (call / "output.json").write_text(json.dumps({
        "ok": True, "segmentation": {"label": "casting", "private": "HIDDEN"},
        "geometry": {"extents": {"$array_inline": [5.11859, 1.8, 2.3]}, "pose": "HIDDEN"},
    }))
    row = driver.stage_row(driver.replay_dev_record(run, 0))
    assert row["policy_stage"] == "pregrasp_failed"
    assert row["public_telemetry"] == {"accepted_casting_extents_m": [5.1186, 2.3, 1.8]}
    assert "HIDDEN" not in json.dumps(row)
    assert driver.public_stage("pre_grasp_failed HIDDEN") is None
