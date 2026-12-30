"""The managed simulation worker has no device URL and no access to validation inputs."""

import json
import subprocess
from types import SimpleNamespace

import pytest

pytest.importorskip("pyrobot_sdk")
from cap_harness.pyrobot import fix
from cap_harness.pyrobot.tasks import task_spec


def test_blind_partition_is_disjoint_and_sealed(tmp_path):
    config = dict(heldout_count=3, dev_seeds=[4, 5], unseen_seeds=[6])
    source = tmp_path / "seeds.json"
    for seeds in ([3], [4], [6], [0], [7, 7], [True], [], ["7"]):
        source.write_text(json.dumps(seeds))
        with pytest.raises(ValueError):
            fix._blind_set(tmp_path, source, config)
    digest = fix._blind_set(tmp_path, None, config)
    assert digest == fix._blind_set(tmp_path, None, config)
    source.write_text("[7, 8]")
    with pytest.raises(ValueError, match="resume"):
        fix._blind_set(tmp_path, source, config)


def test_tool_settings_forward_active_providers_by_name(tmp_path, monkeypatch):
    monkeypatch.setenv("CAP_HARNESS_SAM3_URL", "https://example.invalid/private-endpoint")
    monkeypatch.setenv("CAP_HARNESS_GRASPNET_URL", "https://example.invalid/disabled")
    monkeypatch.setenv("PYROBOT_REPOS", "local-repos")
    monkeypatch.setenv("PYROBOT_MODEL_KEY", "model-only")
    tools = fix.tool_settings(tmp_path, dict(vision=True, feedback=False))
    assert {"CAP_HARNESS_SAM3_URL", "PYROBOT_REPOS"} <= set(tools["env_vars"])
    assert "CAP_HARNESS_GRASPNET_URL" not in tools["env_vars"]
    assert "PYROBOT_MODEL_KEY" not in tools["env_vars"]
    assert "example.invalid" not in json.dumps(tools)


def test_bad_blind_list_can_be_corrected_without_replacing_experiment(tmp_path, monkeypatch):
    source = tmp_path / "requested.json"
    args = SimpleNamespace(
        workers=1,
        output_root=tmp_path,
        blind_seeds=source,
        gpu=0,
        model="unused",
        versions=1,
        goal="locate both",
    )
    monkeypatch.setattr(fix, "simulation_fingerprint", lambda: "same")
    monkeypatch.setattr(fix, "_codex", lambda *a, **k: pytest.fail("unexpected model call"))
    source.write_text("[51]")
    with pytest.raises(ValueError, match="Blind seeds"):
        fix.run(args)
    assert not (tmp_path / "campaign").exists()
    source.write_text("[101]")
    monkeypatch.setattr(fix, "_resolve", lambda *a: "locate")
    native = fix._script

    def start(name, *argv):
        if name == "dispatch.py":
            raise InterruptedError
        native(name, *argv)

    monkeypatch.setattr(fix, "_script", start)
    for _ in range(2):
        with pytest.raises(InterruptedError):
            fix.run(args)
    assert json.loads((tmp_path / "blind-seeds.json").read_text()) == [101]
    source.write_text("[102]")
    with pytest.raises(ValueError, match="resume"):
        fix.run(args)


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(fix.ROOT / "experiments/pyrobot"))
    monkeypatch.syspath_prepend(str(fix.SCRIPTS))
    import pyrobot_worker as module

    (tmp_path / "experiment.json").write_text(
        json.dumps(dict(workers=1, versions=2, gpu=0, feedback=False, vision=False))
    )
    root = tmp_path / "campaign"
    root.mkdir()
    (root / "tasks.json").write_text(json.dumps([task_spec("transfer")]))
    w = module.Worker(tmp_path)
    w.methods = {"get_state", "move_to_pose", "set_gripper", "stop", "capture"}
    return w


def save_snapshot(path, methods, *, motion_enabled):
    (path / "source").mkdir(exist_ok=True)
    (path / "pyrobot").mkdir(exist_ok=True)
    (path / "source/program-result.json").write_text(
        json.dumps(dict(capabilities=dict(data=dict(supported_apis=methods)), views=[]))
    )
    (path / "pyrobot/execution.json").write_text(json.dumps(dict(motion_enabled=motion_enabled)))


def test_worker_obeys_session_permissions_before_sweep(worker, tmp_path, monkeypatch):
    methods = ["get_state", "capture", "set_gripper", "move_joint_trajectory", "stop"]
    save_snapshot(tmp_path, methods, motion_enabled=False)
    monkeypatch.setattr(worker, "sweep", lambda *_: [tmp_path])
    obs = json.loads(worker.observe()[0])
    assert set(obs["api"]["methods"]) == {"get_state", "capture", "stop"}
    assert obs["snapshot"]["capabilities"]["data"]["supported_apis"] == methods
    assert obs["snapshot"]["motion_enabled"] is False
    worker.validate("result=pyrobot.stop()")
    with pytest.raises(ValueError, match="Unavailable SDK calls"):
        worker.submit("result=pyrobot.set_gripper('open', 'left')", "initial", "test")
    assert not worker.history


def test_worker_optional_diagnostics_do_not_include_internal_path(worker):
    worker.config.update(scene=True, curobo=True)
    worker.validate("result=plan_motion([],None,[],'left',collision_scene({}))", readonly=True)
    trial = dict(
        passed=False,
        program_ok=True,
        failed_call=None,
        error=None,
        actions=[
            dict(tool="contact_grasps", scores=[0.23], index=2),
            dict(
                tool="plan_motion",
                index=3,
                candidate=None,
                boxes=2,
                diagnostics={
                    "attempted": [0, 1],
                    "resume_index": 2,
                    "last_failure": {"failed_segment": 1, "failure": "collision", "legs": [1, 2]},
                },
            ),
        ],
    )
    assert "checks" not in worker.evidence(trial)
    worker.config["feedback"] = True
    assert worker.evidence(trial)["checks"] == [
        dict(call=2, candidates=1),
        dict(
            call=3,
            plan_found=False,
            obstacle_boxes=2,
            failed_segment=1,
            failure="collision",
            resume_index=2,
        ),
    ]


@pytest.mark.parametrize(
    "passed,intersected,attested",
    [(True, True, True), (False, False, True), (True, False, False), (True, False, None)],
)
def test_unqualified_policy_never_freezes(
    worker, tmp_path, monkeypatch, passed, intersected, attested
):
    from pyrobot_worker import assess, select, sha256_file

    initial = worker.program("v00")
    initial.write_text("result=0")
    selected = worker.task / "fix_code.py"
    selected.write_text("result=1")

    def entry(path, passes):
        return dict(
            sha256=sha256_file(path),
            score=dict(
                rank=[passes],
                sha256=sha256_file(path),
                protocol_passes=passes,
                trials=15,
                contact_flags=0,
            ),
        )

    worker.history = {"v00": entry(initial, 0), "v01": entry(selected, 1)}
    choice = dict(select(worker.evaluated()), author_measurements_ok=attested)
    (worker.task / "selection.json").write_text(json.dumps(dict(choice, protocol_passes=15)))
    with pytest.raises(ValueError, match="ledger"):
        assess(worker, tmp_path)
    (worker.task / "selection.json").write_text(json.dumps(choice))
    seeds = tmp_path / "blind-seeds.json"
    seeds.write_text("[101]")
    worker.config.update(blind_sha256=sha256_file(seeds), simulation="same")
    identity = dict(
        code_sha256=choice["sha256"], simulation_sha256="same", seeds=list(range(1, 51))
    )
    path = worker.task / "validation/runs/r"
    (path / "evaluation").mkdir(parents=True)
    (path / "evaluation/protocol.json").write_text('{"collision":false}')
    path.joinpath("manifest.json").write_text(
        json.dumps(
            dict(
                identity=identity,
                status="complete",
                results={
                    str(n): dict(task_success=True, program_ok=True, run_dir=str(path))
                    for n in identity["seeds"]
                },
            )
        )
    )
    worker.debug.mkdir()
    (worker.debug / "check.json").write_text(
        json.dumps(dict(trials=[dict(protocol_success=True, collision=False)]))
    )
    seen = []

    def sweep(program, directory, group):
        seen.append((program, group))
        (directory / "evaluation").mkdir(parents=True)
        (directory / "evaluation/protocol.json").write_text(
            json.dumps(
                dict(collision=False, self_contact={"links": ["a", "b"]} if intersected else None)
            )
        )
        (directory / "outcome.json").write_text(
            json.dumps(dict(protocol_success=program == initial or passed))
        )
        return [directory]

    monkeypatch.setattr(worker, "sweep", sweep)
    assess(worker, tmp_path)
    assert seen == [(selected, [101]), (initial, [101])]
    result = json.loads((tmp_path / "assessment.json").read_text())
    assert result["first_blind"]["passes"] == 1
    assert result["replicated"] is passed
    assert result["author_measurements_ok"] is attested
    assert result["contact_flags"]["blind"] == int(intersected)
    assert not result["freeze_eligible"] and not (tmp_path / "frozen").exists()
    seeds.write_text("[102]")
    with pytest.raises(ValueError, match="Sealed"):
        assess(worker, tmp_path)


def test_catalog_selection(monkeypatch, tmp_path):
    assert fix._resolve("swap", "", tmp_path) == "swap"
    monkeypatch.setattr(fix, "_codex", lambda *a, **k: '{"task":"locate"}')
    assert fix._resolve("locate both", "", tmp_path) == "locate"
    monkeypatch.setattr(fix, "_codex", lambda *a, **k: '{"task":"unsupported"}')
    with pytest.raises(ValueError, match="uniquely"):
        fix._resolve("another scene", "", tmp_path)


def test_observation_gate_and_preflight(worker):
    worker.validate("result = pyrobot.capture('head')", readonly=True)
    for expr in (
        "pyrobot.stop()",
        "pyrobot.set_gripper('open', 'left')",
        "pyrobot.get_station()",
        "load_array('old')",
    ):
        with pytest.raises(ValueError):
            worker.probe("result = " + expr)
    with pytest.raises(ValueError):
        worker.submit("import os\nresult = 0", "initial", "")
    assert not worker.history and not worker.debug.exists()
    assert not list(worker.code.glob("*.py"))


def test_evidence_has_no_hidden_condition_or_trial_path(worker):
    row = dict(
        condition="secret",
        joints="secret",
        passed=False,
        failed_call=None,
        path="secret",
        program_ok=False,
        events=[dict(event="contact")],
        final_errors_m={"object": 0.01},
        rejected_ik={"residual": 0.001},
        error="rejected",
    )
    basic = worker.evidence(row)
    assert set(basic) == {"passed", "failed_call", "program_ok", "error"}
    item = dict(counts=dict(passed=1, collision=2, lifted=5))
    assert worker.public_counts(item) == dict(passed=1, program_ok=0, protocol_success=0)
    worker.config["feedback"] = True
    assert worker.public_counts(item) == item["counts"]
    summary = worker.evidence(row, compact=True)
    assert "secret" not in json.dumps(summary)
    assert summary["events"] == {"contact": 1} and "rejected_ik" in summary
    assert worker.evidence(row)["events"] == row["events"]
    row["actions"] = [
        dict(index=1, uncertain=["xmax"], secret=[1]),
        dict(index=2, candidate=0, boxes=0),
    ]
    summary = worker.evidence(row, compact=True)
    assert summary["checks"] == [
        dict(call=1, uncertain=["xmax"]),
        dict(call=2, plan_found=True, obstacle_boxes=0),
    ]
    assert "secret" not in json.dumps(summary)
    for name in ("../holdout", "v99"):
        with pytest.raises(ValueError):
            worker.inspect_trial(name, 0)

    row["actions"] = [
        dict(
            index=3,
            candidate=None,
            boxes=1,
            diagnostics=dict(
                first_block={"link": "finger"}, reachable=[5, 1, 0], indices=[4, 2], secret=1
            ),
        )
    ]
    row["events"] = [
        dict(object="A", event="released_on_support"),
        dict(object="A", event="contact", call=4, after_release=True, link="hand"),
        dict(object="B", event="contact", call=5, after_release=True, link="wrist"),
        dict(object="A", event="post_release_drift", call=6, displacement_m=0.02),
    ]
    result = worker.evidence(row, compact=True)
    assert result["disturbance"] == dict(
        object="A", call=6, last_contact={"link": "hand", "call": 4}, displacement_m=0.02
    )
    assert result["checks"] == [
        dict(
            call=3,
            plan_found=False,
            obstacle_boxes=1,
            first_block={"link": "finger"},
            failed_segment=2,
        )
    ]
    terminal = dict(ik_rejections={"no_reference_solution": 1}, blocked_candidates=0)
    row["actions"][0]["diagnostics"].update(exhausted=terminal, reasons={"earlier": 7})
    assert worker.evidence(row, compact=True)["checks"] == [
        dict(call=3, plan_found=False, obstacle_boxes=1, failed_segment=2, exhausted=terminal)
    ]


def test_probe_can_show_small_arrays_from_own_run_only(worker, tmp_path):
    import numpy as np

    root = tmp_path / "probe"
    arrays = root / "pyrobot/run/test/arrays"
    arrays.mkdir(parents=True)
    (root / "source").mkdir()
    (root / "outcome.json").write_text('{"error":null}')
    (root / "source/program-result.json").write_text(
        '[{"ref":"a"},{"ref":"b"},{"ref":"../../unknown"},{"ref":[]}]'
    )
    np.save(arrays / "a.npy", [1.5, 2.5])
    np.save(arrays / "b.npy", np.ones((8, 10)))
    assert json.loads(worker.result(root)["result"]) == [
        [1.5, 2.5],
        {"ref": "b"},
        {"ref": "../../unknown"},
        {"ref": []},
    ]


def test_sweep_serializes_only_matching_output_before_looking_up_results(worker, monkeypatch):
    import fcntl

    import pyrobot_worker as mod

    worker.config["simulation"] = "same"
    monkeypatch.setattr(mod, "build_identity", lambda **kw: {"simulation_sha256": "same"})
    dest = worker.version_dir("v00")
    seen = []

    def lookup(path, benchmark, suite, seed, identity):
        with (path / "sweep.log").open("a") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seen.append(seed)
        return {"_run_dir": path / str(seed)}

    monkeypatch.setattr(mod, "existing_outcome", lookup)
    assert worker.sweep(worker.program("v00"), dest, [4, 7]) == [dest / "4", dest / "7"]
    assert seen == [4, 7]
    with (dest / "sweep.log").open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_large_submit_retains_full_evidence_as_one_json_reply(worker, monkeypatch):
    import asyncio

    from mcp.server.fastmcp import FastMCP

    worker.config["practice"] = True
    reply = dict(version="v00", trials=[{"errors": [{"joint": k} for k in range(50)]}] * 15)
    monkeypatch.setattr(worker, "evaluate", lambda _: reply)
    service = FastMCP("simulation")
    service.tool(structured_output=False)(worker.submit)
    args = dict(code="result=0", mode="initial", change="example")
    (text,) = asyncio.run(service.call_tool("submit", args))
    assert json.loads(text.text) == reply
    assert "\n" not in text.text


def test_interrupted_sweep_and_failed_selection(worker, monkeypatch, tmp_path):
    source = "result = pyrobot.get_state('left')\n"

    def interrupted(*_):
        raise RuntimeError("incomplete")

    monkeypatch.setattr(worker, "sweep", interrupted)
    with pytest.raises(RuntimeError):
        worker.submit(source, "initial", "read")
    retry = type(worker)(tmp_path)
    assert len(retry.history) == 1 and not retry.evaluated()
    with pytest.raises(ValueError):
        retry.finish("blocked", "not-applicable", "crashed", False)
    import pyrobot_worker as mod

    row = dict(
        passed=False,
        program_ok=True,
        collision=False,
        reached_sdk=True,
        lifted=False,
        released_after_lift=False,
        moved=False,
        error=None,
        failed_call=None,
    )

    def complete(_, dest, seeds):
        if dest.name == "explore":
            return [tmp_path]
        dest.mkdir(parents=True)
        return list(seeds)

    monkeypatch.setattr(retry, "sweep", complete)
    monkeypatch.setattr(mod, "report", lambda runs: dict(counts={}, trials=[row] * len(runs)))
    save_snapshot(tmp_path, ["get_state"], motion_enabled=False)
    notice = json.loads(retry.observe()[0])
    assert notice["selected"] == "v00"
    assert notice["remaining"] == 1 and notice["source"] == source
    (response,) = notice["resumed"]
    assert response["version"] == "v00" and len(response["trials"]) == len(retry.dev)
    assert list(notice)[:2] == ["total_versions", "max_characters"]
    assert list(notice).index("remaining") < list(notice).index("api")
    assert list(response).index("remaining") < list(response).index("trials")
    assert "resumed" not in json.loads(retry.observe()[0])
    for field in ("snapshot", "source", "history", "api"):
        assert json.loads(retry.observe(field)[0]) == {field: notice[field]}
    with pytest.raises(ValueError, match="Available fields"):
        retry.observe("blind")
    monkeypatch.setattr(retry, "sweep", lambda *_, **kw: [tmp_path])
    (tmp_path / "outcome.json").write_text(json.dumps({"error": None}))
    assert json.loads(retry.inspect_trial("v00", 0, "source")) == {"source": source}
    with pytest.raises(ValueError, match="Available fields"):
        retry.inspect_trial("v00", 0, "actions")
    retry.validate(source)
    retry.program("v00").write_text("result=0")
    with pytest.raises(ValueError, match="changed"):
        retry.finish("blocked", "not-applicable", "failed", False)
    retry.program("v00").write_text(source)
    choice = retry.finish("blocked", "not-applicable", "failed", False)
    assert choice["status"] == "failure_sample"
    assert not mod.read(retry.task / "selection.json")["author_measurements_ok"]
    assert (retry.task / "fix_code.py").read_text() == source
    retry.methods = worker.methods
    with pytest.raises(ValueError, match="closed"):
        retry.validate(source)


def test_native_task_context_preserves_utterance_and_separates_calibration():
    from cap_harness.contracts import TaskContext
    from cap_harness.pyrobot.tasks import GOALS, TASKS, assignment, get_task_context

    user = "把红罐拿起来再放回原处。"
    ctx = get_task_context("lift", user)
    assert isinstance(ctx, TaskContext) and ctx.language == user
    assert ctx.metadata["tool"]["link"] == "Link_hand_l"
    assert ctx.metadata["episode_max_steps"] == 150000
    assert "120 mm" in ctx.metadata["criteria"]
    text = assignment(task_spec("lift", user))
    assert text.count(user) == text.count("120 mm") == text.count("Tool calibration") == 1
    assert "black" in text and "along the can axis" not in text
    for name in TASKS:
        spec = task_spec(name, GOALS[name])
        assert assignment(spec).count(GOALS[name]) == 1
        assert "along the can axis" not in GOALS[name]
    assert "tool" not in get_task_context("locate").metadata


@pytest.mark.parametrize("level", ["tools", "practice", "full"])
def test_managed_dispatch_uses_reviewed_shared_sources(tmp_path, monkeypatch, level):
    monkeypatch.setenv("ASPIRE_PYROBOT_GUIDANCE", level)
    user = "Have the two cans trade places."
    task = task_spec("swap", user)
    (tmp_path / "tasks.json").write_text(json.dumps([task]))
    fix._script(
        "dispatch.py",
        "worker",
        "--managed",
        "--run-root",
        tmp_path,
        "--benchmark",
        "pyrobot-sim",
        "--suite",
        "g1_swap",
        "--task-id",
        "3",
        "--gpu",
        "0",
    )
    text = (tmp_path / "prompts/worker_g1_swap_3.txt").read_text()
    assert text.count(user) == text.count("Tool calibration") == 1
    assert "120 mm" in text and "150000 ticks" in text
    assert ("Use describe" in text) is (level != "practice")
    for topic in ("task-exploration", "localize", "grasp", "transport", "manipulation"):
        assert (topic + ".md ·" in text) is (level != "tools")
    for private in (
        "get_station",
        "along the can axis",
        "panda_hand",
        "close_gripper",
        "solve_ik",
        "FIX_CODE",
        str(tmp_path),
        "51-65",
        "UNSEEN_SEEDS",
        "seed 51",
    ):
        assert private not in text
    with pytest.raises(subprocess.CalledProcessError):
        fix._script(
            "dispatch.py",
            "worker",
            "--managed",
            "--run-root",
            tmp_path,
            "--benchmark",
            "pyrobot-sim",
            "--suite",
            "g1_swap",
            "--task-id",
            "3",
            "--gpu",
            "0",
            "--append",
            tmp_path / "tasks.json",
        )


def test_discovery_describes_exact_enabled_contract(worker, tmp_path, monkeypatch):
    from cap_harness.pyrobot import extensions

    worker.config.update(tool_guide=True, feedback=True)
    for k in ("VISION", "PLANNING", "GRASPS", "SCENE"):
        monkeypatch.setenv("ASPIRE_PYROBOT_" + k, "1")
    monkeypatch.setenv("ASPIRE_PYROBOT_CUROBO_PORT", "1")
    methods = ["capture", "get_state", "move_joint_trajectory"]
    save_snapshot(tmp_path, methods + ["get_station"], motion_enabled=True)
    monkeypatch.setattr(worker, "sweep", lambda *_: [tmp_path])
    with pytest.raises(ValueError, match="observe"):
        worker.describe("sdk")
    worker.spec["metadata"]["private"] = "not shared"
    assert json.loads(worker.observe("task")[0]) == {"task": task_spec("transfer")}
    summary = json.loads(worker.observe()[0])
    assert summary["budget"] == dict(probes_left=3, path_checks_left=8)
    short = summary["api"]
    assert sorted(short["methods"]) == methods
    full = json.loads(worker.observe("api")[0])["api"]
    assert len(json.dumps(short)) < len(json.dumps(full)) * 0.70
    for group, (functions, records) in extensions.catalog(**extensions.features()).items():
        assert short[group]["functions"] == list(functions)
        for name in functions:
            desc = json.loads(worker.describe(name))
            assert desc["functions"] == {name: full[group]["functions"][name]}
            assert desc["records"] == records
            assert desc["limits"] and desc["units"]
    assert "hand_events" in worker.describe("pyrobot.move_joint_trajectory")
    assert "resume_index" in worker.describe("plan_motion")
    assert "get_state('dual').data" in worker.describe("plan_motion")
    assert "1–180" in json.loads(worker.describe("axial_grasps"))["functions"]["axial_grasps"]
    with pytest.raises(ValueError, match=r"observe\('task'\)"):
        worker.describe("task")
    for name in ("pyrobot.get_station", "../experiment.json", "set_gripper"):
        with pytest.raises(ValueError, match="enabled"):
            worker.describe(name)
    monkeypatch.delenv("ASPIRE_PYROBOT_CUROBO_PORT")
    worker.observe()
    with pytest.raises(ValueError, match="enabled"):
        worker.describe("plan_motion")
    worker.config.update(tool_guide=False, feedback=False)
    (worker.code / "probe_0.py").write_text("result=0")
    assert json.loads(worker.observe("budget")[0])["budget"] == dict(
        probes_left=2, path_checks_left=None
    )


def test_recording_is_read_only_bounded_and_scoped(worker, tmp_path, monkeypatch):
    import pyrobot_evidence
    from pyrobot_evidence import review

    monkeypatch.setattr(worker, "sweep", lambda *a: pytest.fail("no sweep"))
    for name, i in (("../holdout", 0), ("v00", -1), ("v00", len(worker.dev))):
        with pytest.raises(ValueError, match="Unknown development"):
            worker.review_evidence(name, i, call=1)
    for selector in (
        {},
        dict(times_s=[]),
        dict(times_s=[float("nan")]),
        dict(times_s=[0] * 6),
        dict(event=-1),
        dict(call=2, event=0),
    ):
        with pytest.raises(ValueError):
            review(tmp_path, [], **selector)
    trace = tmp_path / "trace/calls/one"
    trace.mkdir(parents=True)
    public = dict(tool="pyrobot.set_gripper", index=2, interval_s=[1, 2])
    (trace / "output.json").write_text(json.dumps(dict(activity=[public], condition="private")))
    times = []
    monkeypatch.setattr(pyrobot_evidence, "keyframes", lambda p, t: times.extend(t) or [])
    e = dict(event="contact", call=2, sim_s=1.4)
    (text,) = review(tmp_path, [e], call=2)
    assert json.loads(text.text) == dict(action=public, events=[e]) and times == [1, 1.5, 2]
    (text,) = review(tmp_path, [e], event=0)
    assert json.loads(text.text) == dict(action=public, event=e) and times[-3:] == [1.15, 1.4, 1.65]
    with pytest.raises(ValueError, match="Unknown activity"):
        review(tmp_path, [e], call=0)


def test_tool_only_arm_does_not_gain_extended_feedback(worker, tmp_path, monkeypatch):
    action = dict(index=1, tool="plan_paths", boxes=2, candidate=0, elapsed_s=1)
    more = dict(action, ok=True, inputs={"path": [0]}, interval_s=[1, 2])
    row = dict(
        passed=False,
        program_ok=True,
        failed_call=None,
        error=None,
        actions=[more],
        self_contact=dict(sim_s=2, video_s=1),
        events=[dict(event="grip_ended", peak_s=1, supported=True)],
    )
    worker.config.update(tool_guide=True, feedback=True, practice=False)
    worker.program("v00").write_text("result=0")
    monkeypatch.setattr(worker, "trial", lambda *_: (tmp_path, row))
    monkeypatch.setattr(worker, "result", lambda _: {"result": "0"})
    data = worker.inspect_trial("v00", 0)
    assert data["actions"] == [action]
    assert data["evidence"]["self_contact"] == {"sim_s": 2}
    assert data["evidence"]["events"] == [{"event": "grip_ended"}]
    worker.config["practice"] = True
    trace = tmp_path / "trace/calls/one"
    trace.mkdir(parents=True)
    (trace / "output.json").write_text(json.dumps(dict(activity=[more])))
    full = json.loads(worker.inspect_trial("v00", 0))
    assert "source" not in full and full["actions"][0]["interval_s"] == [1, 2]
    assert full["evidence"]["events"] == row["events"]
    assert json.loads(worker.inspect_trial("v00", 0, "actions")) == {"actions": [more]}


def test_relabel_and_whitespace_do_not_renew_budget(worker, monkeypatch):
    worker.config["versions"] = 8
    for i, mode in enumerate(["Bad contact", "bad-CONTACT", "Bad_contact"]):
        v = f"v{i:02d}"
        worker.history[v] = dict(mode=mode, score={})
        worker.program(v).write_text(f"result={i}")
    monkeypatch.setattr(worker, "evaluate", lambda *_: pytest.fail("no batch"))
    for mode in ("  bad.contact   ", "Bad    Contact", "bad/contact"):
        with pytest.raises(ValueError, match="Mode budget"):
            worker.submit("result=4", mode, "try another idea")
    with pytest.raises(ValueError, match="Already tested as v01"):
        worker.submit("result = 1 # changed spacing only", "different", "test")
    with pytest.raises(ValueError, match="hypothesis"):
        worker.submit("result=42", "different", " ")
    assert len(worker.history) == 3


def test_finished_report_reuses_campaign_validator_and_keeps_proposals_private(worker):
    from pyrobot_worker import candidate, read

    program = "result=1"
    worker.program("v00").write_text(program)
    row = dict(
        program_ok=True,
        passed=False,
        collision=False,
        moved=False,
        lifted=False,
        released_after_lift=False,
        reached_sdk=False,
    )
    worker.history["v00"] = dict(
        mode="start", change="initial", score=candidate(program.encode(), [row])
    )
    extras = [
        dict(skill="grasp.md", verdict="useful", section="observation", evidence="two traces")
    ]
    args = dict(
        findings="blocked",
        skill_verdict="not-applicable",
        skill_evidence="read only",
        author_measurements_ok=False,
        consulted=extras,
    )
    with pytest.raises(ValueError, match="proposed_new"):
        worker.finish(**args, proposed_new=[dict(skill="grasp.md")])
    assert not (worker.task / "selection.json").exists()
    edits = [
        dict(
            skill="grasp.md", change="verify after action", why="motion ended before stable support"
        )
    ]
    assert worker.finish(**args, proposed_edits=edits)["status"] == "failure_sample"
    result = read(worker.task / "skill_report.json")
    assert result["proposed_edits"] == edits and result["consulted"][1:] == extras


@pytest.mark.parametrize("practice", [True, False])
def test_rejected_call_identifies_the_offending_tool_only_with_extra_feedback(worker, practice):
    worker.config.update(planning=True, practice=practice)
    with pytest.raises(TypeError, match="missing") as exc:
        worker.submit("result=0\nresult=plan_paths(arm='left')", "initial", "preflight")
    assert ("line 2: plan_paths:" in str(exc.value)) is practice
    assert not worker.history and not worker.debug.exists()


def test_verifier_only_sees_reviewed_proposal_and_own_runs(worker, monkeypatch, tmp_path):
    import hashlib
    import sys

    import gen_progress
    import pyrobot_verify as verifier

    note = dict(
        **worker.spec,
        skill_library_sha=verifier.skill_library_sha(),
        proposed_edits=[
            dict(skill="pyrobot.md", change="Check optional observations.", why="private reason")
        ],
        consulted=[dict(skill="pyrobot.md", verdict="useful", evidence="private trial")],
    )
    src = worker.task / "skill_report.json"
    src.write_text(json.dumps(note))
    (worker.task / "fix_code.py").write_text("private solution")
    argv = ["verify", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    verifier.main()
    (review,) = (tmp_path / "campaign/verification").glob("*/review.md")
    prompt = review.read_text()
    assert "Check optional observations." in prompt and worker.spec["language"] in prompt
    assert all(
        s not in prompt
        for s in ("private reason", "private trial", "private solution", "51, 52", str(tmp_path))
    )
    assert not (review.parent / "campaign").exists()
    monkeypatch.setattr(sys, "argv", argv + ["--reviewed", "invalid"])
    with pytest.raises(SystemExit):
        verifier.main()
    monkeypatch.setattr(
        sys, "argv", argv + ["--reviewed", hashlib.sha256(review.read_bytes()).hexdigest()]
    )

    def verify(model, log, text, *, tools, schema):
        other = verifier.Worker(review.parent)
        assert text == prompt and other.dev == worker.dev[:5]
        assert not other.history and other.config["versions"] == 2
        assert set(fix.tool_names(other.config)) == {
            "observe",
            "describe",
            "submit",
            "inspect_trial",
        }
        assert schema and "tools.finish.approval_mode" not in tools
        other.ledger.write_text(json.dumps({"v00": {"score": {"protocol_passes": 4}}}))
        return json.dumps({"verdict": "verified", "proposals": [{"disposition": "untested"}]})

    monkeypatch.setattr(fix, "_codex", verify)
    verifier.main()
    result = verifier.read(review.parent / "verification_report.json")
    assert result["passes"] == 4 and result["attempts_used"] == 1
    assert result["proposals"][0]["disposition"] == "untested"
    assert gen_progress.skill_state(worker.task, review.parent) == ("verified", 1)
    with pytest.raises(ValueError, match="threshold"):
        verifier.Worker(review.parent).submit("result=0", "retry", "test")
    assert verifier.skill_library_sha() == note["skill_library_sha"]
    # A completed study is immutable, including when only staging for review.
    proposed = review.parent / "proposed_skills.md"
    before = [path.read_bytes() for path in (review, proposed)]
    verifier.main()
    note["proposed_edits"][0]["change"] = "A different claim"
    src.write_text(json.dumps(note))
    assert gen_progress.skill_state(worker.task, review.parent) == ("proposed", 1)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        verifier.main()
    assert before == [path.read_bytes() for path in (review, proposed)]


def test_verification_cannot_claim_success_by_self_report(worker):
    from pyrobot_verify import verdict

    assert verdict([3, 2], "verified") == "refuted"
    assert verdict([3], "verified") == "void"
    assert verdict([3, 5], "void") == "void"
    assert verdict([2, 4], "verified") == "verified"
