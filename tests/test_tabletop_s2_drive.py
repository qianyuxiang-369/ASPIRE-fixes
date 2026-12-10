from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_stage_c_model_messages_exclude_raw_evidence():
    import importlib.util

    path = ROOT / "runs/auto_tabletop_s2_dev_smoke/drive.py"
    spec = importlib.util.spec_from_file_location("stage_c_test_driver", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    result = {
        "case": 0, "stdout_tail": "HIDDEN_STDOUT", "tool_failures": ["ik_failed"],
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
    assert driver.stage_row(result)["pick_lift_ok"]
    for invalid in ("", "from os import environ", "result ="):
        with pytest.raises((ValueError, SyntaxError)):
            driver.validated_program(invalid)
