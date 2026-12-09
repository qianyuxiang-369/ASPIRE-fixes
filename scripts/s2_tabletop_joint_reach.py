"""S2 tabletop joint reachability pre-flight: base aligned at a working stance + lifter free.

Extends the fixed-base scan (`s2_tabletop_reachability.py`) with the extension set agreed for
the benchmark: `navigate_to_pose` (chassis_drive) and `move_torso` (lifter), waist LOCKED.

For every case and stage the base is placed on the line from the current origin to the
target, facing it, at a set of working distances; the lifter pitches are free, the waist
stays at the installed angle. The left arm + lifter are the only free joints.

Output: reports/s2_tabletop/joint_reach_<manifest>.json

Run (from the ASPIRE repo root):
    third_party/Fenglong_EdenSim/.venv-tabletop/bin/python scripts/s2_tabletop_joint_reach.py \
        --manifest front45_20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "Fenglong_EdenSim"))
sys.path.insert(0, str(ROOT / "scripts"))

import mujoco  # noqa: E402
import mink  # noqa: E402
from mink.limits import ConfigurationLimit, VelocityLimit  # noqa: E402

from s2_tabletop_reachability import (  # noqa: E402
    LAYOUTS, SCENE, TCP_SITE, build_targets, frame, rotation_from_matrix, solve_target, unit,
)
from tabletop_s2.runtime.layout import compile_world  # noqa: E402

LEFT = ["L_shoulder_pitch_joint", "L_shoulder_roll_joint", "L_shoulder_yaw_joint",
        "L_elbow_roll_joint", "L_elbow_yaw_joint", "L_wrist_pitch_joint", "L_wrist_roll_joint"]
LIFTER = ["lifter_pitch_1_joint", "lifter_pitch_2_joint", "lifter_pitch_3_joint"]
STAGES = ["grasp_final", "rotary_final", "spindle_final"]
# (distance, lateral offset) stances: straight approaches first, then small side steps for
# layouts whose fixture sits off the origin->target line (case 18 needs lat=-0.08 at d=0.30).
STANCES = [(0.30, 0.0), (0.40, 0.0), (0.50, 0.0), (0.60, 0.0),
           (0.30, -0.08), (0.30, 0.08), (0.40, -0.08), (0.40, 0.08)]


def nominal_compiled(case):
    placements = case.get("layout", {}).get("stations")
    return compile_world(SCENE, placements, case) if placements is not None \
        else mujoco.MjModel.from_xml_path(str(SCENE))


def target_points(m, case):
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("installed").id)
    mujoco.mj_forward(m, d)
    tg = build_targets(d, case)
    return {s: tg[s]["family"] for s in STAGES}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="front45_20")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--iters", type=int, default=700)
    args = ap.parse_args()

    cases = json.loads((LAYOUTS / f"{args.manifest}.json").read_text())["cases"]
    if args.max_cases:
        cases = cases[: args.max_cases]
    out_path = args.out or (ROOT / "reports" / "s2_tabletop" / f"joint_reach_{args.manifest}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results, errors = {}, []
    t0 = time.time()
    for i, case in enumerate(cases):
        cid = case["id"]
        try:
            m0 = nominal_compiled(case)
            fam0 = target_points(m0, case)
            entry = {}
            for stage in STAGES:
                p0 = np.asarray(fam0[stage][0][0], float)
                u = unit(np.array([p0[0], p0[1], 0.0]))
                yaw_deg = float(np.degrees(np.arctan2(u[1], u[0])))
                best = None
                for d, lat in STANCES:
                    n = np.array([-u[1], u[0], 0.0])
                    bx, by = p0[0] - d * u[0] + lat * n[0], p0[1] - d * u[1] + lat * n[1]
                    station_pose = (bx, by, yaw_deg)
                    m = compile_world(SCENE, case.get("layout", {}).get("stations"), case,
                                      station_pose=station_pose)
                    d0 = mujoco.MjData(m)
                    mujoco.mj_resetDataKeyframe(m, d0, m.key("installed").id)
                    mujoco.mj_forward(m, d0)
                    tg = build_targets(d0, case)[stage]["family"]
                    names = [m.joint(k).name for k in range(m.njnt)]
                    lock = [j for j in names if j not in LEFT + LIFTER and j != "workpiece_free"]
                    vl = VelocityLimit(m, {j: 0.0 for j in lock})
                    q_inst = d0.qpos.copy()
                    qadr = {j: m.joint(j).qposadr[0] for j in names}
                    seeds = [q_inst.copy()]
                    rng = np.random.default_rng(int(case.get("light_seed", 0))
                                                ^ (0x51 + int(d * 100 + lat * 1000)))
                    for _ in range(args.seeds - 1):
                        q = q_inst.copy()
                        for j in LEFT + LIFTER:
                            lo, hi = m.jnt_range[m.joint(j).id]
                            q[qadr[j]] = float(np.clip(q[qadr[j]] + rng.uniform(-0.8, 0.8), lo, hi))
                        seeds.append(q)
                    ok = False
                    for vi, (p, R, theta, _z) in enumerate(tg):
                        task = mink.FrameTask(TCP_SITE, "site", position_cost=1.0,
                                              orientation_cost=1.0, lm_damping=1.0)
                        task.set_target(mink.SE3.from_rotation_and_translation(
                            mink.SO3(wxyz=rotation_from_matrix(R)), p))
                        ok, pe, re, it, sidx = solve_target(m, task, seeds, vl,
                                                           max_iters=args.iters)
                        cand = dict(reachable=bool(ok), pos_err_mm=round(1000.0 * pe, 3),
                                    rot_err_deg=round(float(np.rad2deg(re)), 3),
                                    stance_d=d, variant=vi,
                                    rim_deg=round(float(np.rad2deg(theta)) % 360.0, 1))
                        if best is None or (pe, re) < (best["pos_err_mm"] / 1000.0,
                                                       np.deg2rad(best["rot_err_deg"])):
                            best = cand
                        if ok:
                            break
                    if ok:
                        break
                entry[stage] = best
            results[str(cid)] = entry
        except Exception as exc:  # noqa: BLE001
            import traceback
            errors.append(f"case {cid}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        if (i + 1) % 10 == 0 or i + 1 == len(cases):
            print(f"[{i + 1}/{len(cases)}] {time.time() - t0:.1f}s", flush=True)

    summary = {}
    for s in STAGES:
        rows = [r[s] for r in results.values() if s in r]
        reach = [r for r in rows if r["reachable"]]
        summary[s] = dict(total=len(rows), reachable=len(reach),
                          rate=round(len(reach) / max(1, len(rows)), 4),
                          pos_err_mm_median=round(float(np.median([r["pos_err_mm"] for r in rows])), 2) if rows else None,
                          failing_cases=[int(cid) for cid, r in results.items()
                                         if s in r and not r[s]["reachable"]])
    out = dict(manifest=args.manifest, cases=len(cases), mode="chassis+lifter, waist locked",
               stages=summary, case_results=results, errors=errors,
               wall_s=round(time.time() - t0, 1))
    out_path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "failing_cases"}
                      for k, v in summary.items()}, indent=1))
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
