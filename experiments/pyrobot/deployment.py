"""Freeze a standalone ASPIRE policy and compare SDK evidence without executing it."""

import argparse
import ast
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pyrobot_sdk as sdk

from cap_harness.pyrobot import sdk_policy
from cap_harness.pyrobot.extensions import GROUPS, catalog, features
from cap_harness.pyrobot.native import (
    MOTIONS,
    MUJOCO_EXTENSIONS,
    SDK_VERSION,
)


def snapshot(robot):
    """Read a single sample from each advertised source. No motion or stop calls."""
    result = robot.get_capabilities()
    if not result.success:
        raise RuntimeError(result.error)
    caps = result.data
    observations = {}
    errors = {}

    def read(key, result):
        if not result.success:
            errors[key] = asdict(result.error)
            return None
        return result.data

    for arm in caps.arms:
        for name, method in [
            ("get_state", robot.get_state),
            ("get_raw_wrench", robot.get_raw_wrench),
        ]:
            if name in caps.supported_apis:
                key = f"{name}/{arm}"
                data = read(key, method(arm))
                if data is not None:
                    observations[key] = asdict(data)
    if "capture" in caps.supported_apis:
        for camera in caps.cameras:
            key = "capture/" + camera.name
            obs = read(key, robot.capture(camera.name))
            if obs is None:
                continue
            intr = obs.intrinsics
            depth = obs.depth
            valid = (
                None if depth is None else int(np.count_nonzero(np.isfinite(depth) & (depth > 0)))
            )
            observations[key] = dict(
                camera=obs.camera,
                timestamp=obs.timestamp,
                rgb_shape=obs.rgb.shape,
                depth_shape=None if depth is None else depth.shape,
                valid_depth_pixels=valid,
                intrinsics=asdict(intr) if intr else None,
                camera_pose=asdict(obs.camera_pose) if obs.camera_pose else None,
                rgbd=bool(
                    obs.camera == camera.name
                    and intr
                    and intr.fx > 0
                    and intr.fy > 0
                    and obs.camera_pose
                    and valid
                    and obs.rgb.shape == (intr.height, intr.width, 3)
                    and depth.shape == (intr.height, intr.width)
                ),
            )
    return dict(
        source="sdk_read_only",
        sdk_version=SDK_VERSION,
        captured_at=datetime.now(timezone.utc).isoformat(),
        capabilities=asdict(caps),
        observations=observations,
        errors=errors,
    )


def dependencies(code, **options):
    """Reuse the adapter's syntax/signature check. Never import or exec the policy."""
    nodes = ast.walk(sdk_policy.validate_standalone(code, **options))
    apis = set()
    parameters = {}
    for node in nodes:
        match node:
            case ast.Call(func=ast.Attribute(value=ast.Name(id="pyrobot"), attr=api)):
                apis.add(api)
            case _:
                continue
        # Both extensions shipped under the same SDK version as older request schemas.
        for kw in node.keywords:
            if kw.arg not in ("joint_reference", "hand_events"):
                continue
            if isinstance(kw.value, ast.Constant) and kw.value.value is None:
                continue  # The SDK omits None on the wire.
            parameters.setdefault(api, set()).add(kw.arg)
            if kw.arg == "hand_events" and not (
                isinstance(kw.value, ast.List) and not kw.value.elts
            ):
                apis.add("set_gripper")
    if apis & MUJOCO_EXTENSIONS:
        raise ValueError(f"Simulation-only methods: {sorted(apis & MUJOCO_EXTENSIONS)}")
    if apis & MOTIONS:
        apis.add("stop")  # required by PyRobotSession, never invoked here
    return sorted(apis), {name: sorted(fields) for name, fields in parameters.items()}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def observed_rgbd(session, programs):
    """Evidence from successful projections of exactly this source, not RGB-only captures."""
    events = session.parent / "events.jsonl"
    cameras = set()
    if programs and events.is_file():
        with events.open() as lines:
            for line in lines:
                row = json.loads(line)
                if not row.get("ok") or row.get("policy_file") not in programs:
                    continue
                for item in row.get("activity", ()):
                    if item.get("error"):
                        continue
                    if item["tool"] == "mask_to_point_cloud":
                        cameras.add(item["camera"])
                    elif item["tool"] in {"measure_surface", "fuse_clouds", "depth_visibility"}:
                        cameras.update(item.get("cameras", ()))
    return sorted(cameras)


def freeze(policy, session, out, *, rgbd=(), state=(), evidence=()):
    code = policy.read_bytes()
    logged = session.parent / "policies"
    programs = {
        str(p.relative_to(session.parent)) for p in logged.glob("*.py") if p.read_bytes() == code
    }
    if logged.is_dir() and not programs:
        raise ValueError("Policy does not match a logged program in the source session")
    files = {"policy.py": code, "session.json": session.read_bytes()}
    selection = policy.with_name("selection.json")
    if selection.is_file():
        files["selection.json"] = selection.read_bytes()
        choice = json.loads(files["selection.json"])
        if choice["status"] != "development_pass" or choice["sha256"] != digest(code):
            raise ValueError("Only the unchanged development pass can be packaged")
        if choice.get("contact_flags"):
            raise ValueError("Unresolved contact flags in selected trials")
        if choice.get("author_measurements_ok") is not True:
            raise ValueError("Author flagged unresolved measurement provenance")
    source = json.loads(files["session.json"])
    options = features(source)
    apis, parameters = dependencies(code.decode(), **options)
    caps = source["capabilities"]
    if missing := set(apis) - set(caps["supported_apis"]):
        raise ValueError(f"Source session missing {sorted(missing)}")
    for item in state:
        arm, field = item.split(":")
        if arm not in caps["arms"] or field not in sdk.ArmState.__annotations__:
            raise ValueError(f"Unknown state requirement {item}")
    for item in rgbd:
        if set(item.split(",")) - {c["name"] for c in caps["cameras"]}:
            raise ValueError(f"Unknown camera in {item}")
    for i, path in enumerate(evidence):
        files[f"evidence-{i}-{path.name}"] = path.read_bytes()
    manifest = dict(
        sdk_version=SDK_VERSION,
        required_apis=apis,
        required_parameters=parameters,
        observed_rgbd=observed_rgbd(session, programs),
        rgbd=list(rgbd),
        state=list(state),
        sha256={name: digest(data) for name, data in files.items()},
    )
    names = {n.id for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Name)}
    for key, (functions, _) in catalog(**options).items():
        manifest["required_" + key] = sorted(names.intersection(functions))
    manifest["provider_revisions"] = {
        key: rev
        for key, rev in source.get("provider_revisions", {}).items()
        if {"segment_text", "segment_points", "plan_motion", "contact_grasps"}.intersection(
            manifest.get("required_" + key, [])
        )
    }
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        stage = Path(scratch)
        for name, data in files.items():
            (stage / name).write_bytes(data)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        stage.rename(out)
    return manifest


def verify_bundle(bundle):
    manifest = json.loads((bundle / "manifest.json").read_text())
    for name, sha in manifest["sha256"].items():
        if digest((bundle / name).read_bytes()) != sha:
            raise ValueError(f"File changed: {name}")
    return manifest


def state_reads(policy, arms):
    """Conservative review hints only. A missing field may have a fallback."""
    sides, fields = set(), set()
    for node in ast.walk(ast.parse(policy.read_bytes())):
        match node:
            case ast.Attribute(attr=name) if name in sdk.ArmState.__annotations__:
                fields.add(name)
            case ast.Call(func=ast.Attribute(value=ast.Name(id="pyrobot"), attr="get_state")):
                arm = node.args[0] if node.args else node.keywords[0].value
                if isinstance(arm, ast.Constant) and arm.value in arms:
                    sides.add(arm.value)
                else:
                    sides.update(arms)
    return {f"{side}:{field}" for side in sides for field in fields}


def compare(bundle, target):
    manifest = verify_bundle(bundle)
    src = json.loads((bundle / "session.json").read_text())["capabilities"]
    dst = target["capabilities"]
    apis = set(dst["supported_apis"])
    required_apis = set(manifest["required_apis"])
    required = manifest.get("required_parameters")
    if required is None:  # Bundles frozen before parameter tracking.
        inferred, required = dependencies((bundle / "policy.py").read_text())
        required_apis.update(inferred)
    missing = sorted(required_apis - apis)
    blocked = [f"api/{api}" for api in missing]
    unknown = []
    for kind in GROUPS:
        for name in manifest.get("required_" + kind, []):
            if name not in target.get(kind + "_functions", []):
                unknown.append(f"{kind}/{name}")
    for name, rev in manifest.get("provider_revisions", {}).items():
        recorded = target.get("provider_revisions", {}).get(name)
        if recorded != rev:
            (blocked if recorded else unknown).append(f"{name}/revision")
    for api, fields in required.items():
        if api not in apis:
            continue
        supported = target.get("supported_parameters", {}).get(api)
        for field in fields:
            if supported is None or field not in supported:
                (unknown if supported is None else blocked).append(f"parameter/{api}/{field}")
    samples = target.get("observations", {})
    for key in (
        "robot_model",
        "arms",
        "ee_links",
        "joint_names",
        "end_effectors",
        "gripper_limits",
    ):
        if dst[key] != src[key]:
            blocked.append(key)
    if not samples:
        unknown.append("no read-only observations")
    context = {}
    if {"plan_paths", "plan_view"}.intersection(manifest.get("required_planning", [])):
        from cap_harness.pyrobot.planning import check_context

        if dst["robot_model"] != "agibot_g1":
            blocked.append("planning/robot_model")
        elif "joint_names" not in blocked:
            states = {arm: samples.get("get_state/" + arm) for arm in src["arms"]}
            try:
                context = check_context({arm: s for arm, s in states.items() if s})
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                unknown.append(f"planning/context: {exc}")
            for arm in states:
                if arm not in context:
                    unknown.append("planning/fixed_torso/" + arm)
                elif not context[arm]["matches_planner"]:
                    blocked.append("planning/fixed_torso/" + arm)
    if "plan_scene" in manifest.get("required_scene", []) or manifest.get("required_curobo"):
        from cap_harness.pyrobot.planning import check_context

        states = {a: samples.get(f"get_state/{a}") for a in ("left", "right")}
        head = samples.get("capture/head", {}).get("camera_pose")
        if dst["robot_model"] != "agibot_g1":
            blocked.append("scene/robot_model")
        elif not all(states.values()) or not head:
            unknown.append("scene/dual_state_and_head_pose")
        elif states["left"].get("opening_ratio") is None:
            blocked.append("scene/left_opening_ratio")
        elif "joint_names" not in blocked:
            try:
                context["measured"] = check_context(states, head_pose=head)
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                unknown.append(f"scene/context: {exc}")
    sdk_version = target.get("sdk_version") or dst.get("sdk_version")
    if sdk_version != manifest["sdk_version"]:
        unknown.append("sdk_version")
    for api in ("get_state", "get_raw_wrench"):
        if api in required_apis and api in apis:
            for arm in src["arms"]:
                if f"{api}/{arm}" not in samples:
                    unknown.append(f"{api}/{arm}")
    required_state = set(manifest["state"])
    reads = (
        state_reads(bundle / "policy.py", src["arms"]) if "get_state" in required_apis else set()
    )
    for field in sorted(required_state | reads):
        arm, attr = field.split(":")
        state = samples.get("get_state/" + arm)
        if state is None or state.get(attr) is None:
            (blocked if state is not None and field in required_state else unknown).append(field)
    cameras = {c["name"] for c in dst["cameras"] if c["rgb"] and c["depth"]}
    rgbd = manifest["rgbd"] or manifest.get("observed_rgbd", [])
    if "capture" in required_apis and not rgbd:
        unknown.append("camera requirements unspecified")
    for group in rgbd:
        keys = ["capture/" + name for name in group.split(",") if name in cameras]
        if any(samples.get(k, {}).get("rgbd") for k in keys):
            continue
        (unknown if any(k not in samples for k in keys) else blocked).append("rgbd/" + group)
    return dict(
        source=target.get("source"),
        policy_sha256=manifest["sha256"]["policy.py"],
        planning_context=context,
        blocked=blocked,
        unverified=unknown,
        errors=target.get("errors", {}),
        reasons={k: v for k, v in target.get("blockers", {}).items() if k in missing},
        api_removed=sorted(set(src["supported_apis"]) - apis),
        api_added=sorted(apis - set(src["supported_apis"])),
        rgbd_removed=sorted(
            c["name"]
            for c in src["cameras"]
            if c["rgb"] and c["depth"] and c["name"] not in cameras
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    inspect = subs.add_parser(
        "inspect", help="open an exclusive SDK session and sample read-only data"
    )
    inspect.add_argument("--backend-url", required=True)
    inspect.add_argument("--out", type=Path, required=True)
    pack = subs.add_parser("freeze")
    for name in ("policy", "session", "out"):
        pack.add_argument("--" + name, type=Path, required=True)
    pack.add_argument(
        "--rgbd", action="append", default=[], help="camera or comma-separated alternatives"
    )
    pack.add_argument("--state", action="append", default=[], help="arm:field")
    pack.add_argument("--evidence", action="append", default=[], type=Path)
    check = subs.add_parser("compare")
    check.add_argument("--bundle", type=Path, required=True)
    check.add_argument("--target", type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "inspect":
        with args["out"].open("x") as f, sdk.Robot(args["backend_url"]) as robot:
            result = snapshot(robot)
            json.dump(result, f, indent=2, allow_nan=False)
        return int(bool(result["errors"]))
    if command == "freeze":
        print(json.dumps(freeze(**args), indent=2))
        return 0
    result = compare(args["bundle"], json.loads(args["target"].read_text()))
    print(json.dumps(result, indent=2))
    return 1 if result["blocked"] else 2 if result["unverified"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
