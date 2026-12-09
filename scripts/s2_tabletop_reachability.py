"""S2 tabletop left-arm reachability pre-flight (fixed base, waist/lifter/head/R-arm frozen).

Tool-frame convention (verified on the model, scene_v6c):
  - TCP site `pneumatic_grasp_tcp`: local z = tool long axis (+0.35 m from the gripper base
    to the TCP), local x = jaw closing axis, local y = disk normal while a disk is held
    (the installed keyframe holds a flat disk: site y ~= world up).
  - The V pads close along site x and straddle the rim (pads at +-53 mm, open lip 97 mm vs
    disk 95 mm); the TCP is the **disk centre** (21 mm in front of the pad planes).

Because the casting rim is uniform and the tool is symmetric about the disk normal, the
grasp roll is free: every stage is scanned over tool-axis azimuths about the disk normal
and both disk-normal signs (best over the family = the honest "can the arm do this pose").

  grasp_*    flat disk on the table:  y=+-up,     z swept in the horizontal plane
  rotary_*   flat disk over the seat: y=+-up,     z swept in the horizontal plane
  spindle_*  vertical disk at seat:   y=+-face_z, z swept in the disk plane

IK: mink 1.4; the left arm's 7 DoF are free, every other joint is velocity-frozen at the
installed keyframe (mink VelocityLimit = 0); joint ranges enforced (ConfigurationLimit).
Per target two results are reported: position-only (can the arm reach the point at all)
and full 6D (can it hold the required disk orientation there).

Run with the tabletop venv (from the ASPIRE repo root):
    third_party/Fenglong_EdenSim/.venv-tabletop/bin/python scripts/s2_tabletop_reachability.py \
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
CLONE = ROOT / "third_party" / "Fenglong_EdenSim"
sys.path.insert(0, str(CLONE))

import mujoco  # noqa: E402
import mink  # noqa: E402
from mink.limits import ConfigurationLimit, VelocityLimit  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from tabletop_s2.runtime.layout import compile_world  # noqa: E402

SCENE = CLONE / "tabletop_s2" / "scene" / "station.xml"
LAYOUTS = CLONE / "tabletop_s2" / "layouts"
TCP_SITE = "pneumatic_grasp_tcp"
PART_Z = 0.0138   # casting centre height above the table (Plant placement)
PART_R = 0.0475   # casting outer radius
N_AZ = 8          # rim azimuth samples per sign


def frame(item) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = item.xmat.reshape(3, 3)
    T[:3, 3] = item.xpos
    return T


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def R_from_axes(y, z) -> np.ndarray:
    """Right-handed site rotation with local y and z pinned (x = y x z, re-orthonormalised)."""
    y = unit(y)
    z = unit(np.asarray(z, float) - y * np.dot(y, z))
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def rotation_from_matrix(R) -> np.ndarray:
    return np.roll(Rotation.from_matrix(R).as_quat(), 1)  # mink SO3 wants wxyz


def solve_target(m, task, seeds, vel_limit, max_iters=400, dt=0.01,
                 pos_tol=2e-3, rot_tol_deg=3.0, check_rot=True):
    rot_tol = np.deg2rad(rot_tol_deg)
    best = None
    for sidx, q_seed in enumerate(seeds):
        config = mink.Configuration(m)
        config.q[:] = q_seed
        config.update()
        limits = [ConfigurationLimit(m), vel_limit]
        it = 0
        for it in range(max_iters):
            vel = mink.solve_ik(config, [task], dt, "daqp", 1e-3, limits=limits)
            config.integrate_inplace(vel, dt)
            err = task.compute_error(config)
            pe, re = float(np.linalg.norm(err[:3])), float(np.linalg.norm(err[3:]))
            done = (pe < 1e-4 and re < 1e-4) if check_rot else (pe < 1e-4)
            if done:
                break
        if best is None or (pe, re) < (best[0], best[1]):
            best = (pe, re, it + 1, sidx)
        ok = (pe <= pos_tol and re <= rot_tol) if check_rot else (pe <= pos_tol)
        if ok:
            return True, pe, re, it + 1, sidx
    pe, re, it, sidx = best
    return False, pe, re, it, sidx


def in_plane_basis(normal):
    """Two orthonormal in-plane axes for a disk whose normal is `normal` (world up preferred)."""
    normal = unit(normal)
    world_up = np.array([0.0, 0.0, 1.0])
    e1 = world_up - normal * np.dot(world_up, normal)
    if np.linalg.norm(e1) < 0.2:  # normal ~ vertical: use world x as the reference
        e1 = np.array([1.0, 0.0, 0.0]) - normal * normal[0]
    e1 = unit(e1)
    e2 = np.cross(normal, e1)
    return e1, e2


def azimuth_family(center, normal, *, signs=(1, -1), n=N_AZ):
    """Disk-centre TCP poses: site y = disk normal, tool axis z swept around the normal.

    The V pads close along site x and straddle the rim (open lip 97 mm vs disk 95 mm);
    the TCP is the disk centre (pads at +-53 mm, TCP 21 mm in front of the pad planes).
    """
    e1, e2 = in_plane_basis(normal)
    out = []
    for k in range(n):
        theta = 2.0 * np.pi * k / n
        z_axis = np.cos(theta) * e1 + np.sin(theta) * e2  # gripper -> disk centre
        for s in signs:
            out.append((np.asarray(center, float), R_from_axes(s * normal, z_axis), float(theta), z_axis))
    return out


def build_targets(d, case):
    table = frame(d.body("surveyed_table"))
    up = unit(table[:3, 2])
    wp = (table @ np.array([case["x_m"], case["y_m"], PART_Z, 1.0]))[:3]
    rotary = frame(d.site("rotary_fit_face"))
    spindle = frame(d.site("spindle_fit_face"))
    rz = unit(rotary[:3, 2])
    sz = unit(spindle[:3, 2])

    grasp_r = azimuth_family(wp, up)
    rotary_r = azimuth_family(rotary[:3, 3], rz)
    spindle_r = azimuth_family(spindle[:3, 3], sz)

    return {
        "grasp_approach": dict(family=[(p - z * 0.08, R, th, z) for (p, R, th, z) in grasp_r]),
        "grasp_final": dict(family=grasp_r),
        "rotary_approach": dict(family=[(p + up * 0.10, R, th, z) for (p, R, th, z) in rotary_r]),
        "rotary_final": dict(family=rotary_r),
        "spindle_approach": dict(family=[(p + sz * 0.10, R, th, z) for (p, R, th, z) in spindle_r]),
        "spindle_final": dict(family=[(p + sz * 0.02, R, th, z) for (p, R, th, z) in spindle_r]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="front45_20")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-cases", type=int, default=None)
    args = ap.parse_args()

    manifest_path = LAYOUTS / f"{args.manifest}.json"
    cases = json.loads(manifest_path.read_text())["cases"]
    if args.max_cases:
        cases = cases[: args.max_cases]
    out_path = args.out or (ROOT / "reports" / "s2_tabletop" / f"reachability_{args.manifest}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base_model = mujoco.MjModel.from_xml_path(str(SCENE))
    names = [base_model.joint(i).name for i in range(base_model.njnt)]
    left = [j for j in names if j.startswith("L_")]
    lock = [j for j in names if j not in left and j != "workpiece_free"]

    results, errors = {}, []
    t0 = time.time()
    for i, case in enumerate(cases):
        cid = case["id"]
        try:
            placements = case.get("layout", {}).get("stations")
            m = compile_world(SCENE, placements, case) if placements is not None \
                else mujoco.MjModel.from_xml_path(str(SCENE))
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, m.key("installed").id)
            mujoco.mj_forward(m, d)
            q_inst = d.qpos.copy()
            targets = build_targets(d, case)
            vel_limit = VelocityLimit(m, {j: 0.0 for j in lock})
            rng = np.random.default_rng(int(case.get("light_seed", 0)) ^ 0x5EED)
            qadr = {j: m.joint(j).qposadr[0] for j in names}
            lo = np.array([m.jnt_range[m.joint(j).id][0] for j in left])
            hi = np.array([m.jnt_range[m.joint(j).id][1] for j in left])
            seeds = [q_inst.copy()]
            for _ in range(2):
                q = q_inst.copy()
                for k, j in enumerate(left):
                    q[qadr[j]] = float(np.clip(q[qadr[j]] + rng.uniform(-1.0, 1.0), lo[k], hi[k]))
                seeds.append(q)

            entry = {}
            for tname, spec in targets.items():
                family = spec["family"]
                # 1) position-only over a subset of rim points
                pos_rows = []
                for p, _R, _th, _u in family[::4]:
                    pos_task = mink.FrameTask(TCP_SITE, "site", position_cost=1.0,
                                              orientation_cost=0.0, lm_damping=1.0)
                    pos_task.set_target(mink.SE3.from_rotation_and_translation(
                        mink.SO3(wxyz=np.array([1.0, 0.0, 0.0, 0.0])), p))
                    p_ok, p_pe, _p_re, _p_it, _p_s = solve_target(
                        m, pos_task, seeds, vel_limit, max_iters=500, check_rot=False)
                    pos_rows.append((p_ok, p_pe))
                pos_ok = any(ok for ok, _ in pos_rows)
                pos_pe = min(pe for _, pe in pos_rows)
                # 2) full 6D over the rim family (ordered by preference)
                best = None
                for vi, (p, R, theta, _u) in enumerate(family):
                    task = mink.FrameTask(TCP_SITE, "site", position_cost=1.0,
                                          orientation_cost=1.0, lm_damping=1.0)
                    task.set_target(mink.SE3.from_rotation_and_translation(
                        mink.SO3(wxyz=rotation_from_matrix(R)), p))
                    ok, pe, re, it, sidx = solve_target(m, task, seeds, vel_limit)
                    cand = dict(reachable=bool(ok), pos_err_mm=round(1000.0 * pe, 3),
                                rot_err_deg=round(float(np.rad2deg(re)), 3),
                                iters=int(it), seed=sidx, variant=vi,
                                rim_deg=round(float(np.rad2deg(theta)) % 360.0, 1))
                    if best is None or (pe, re) < (best["pos_err_mm"] / 1000.0,
                                                   np.deg2rad(best["rot_err_deg"])):
                        best = cand
                    if ok:
                        break
                best.update(pos_only_reachable=bool(pos_ok), pos_only_err_mm=round(1000.0 * pos_pe, 3))
                entry[tname] = best
            results[str(cid)] = dict(face=case.get("face"), x_m=case["x_m"], y_m=case["y_m"],
                                     yaw_deg=case["yaw_deg"], targets=entry)
        except Exception as exc:  # noqa: BLE001 - report, keep scanning
            errors.append(f"case {cid}: {type(exc).__name__}: {exc}")
        if (i + 1) % 10 == 0 or i + 1 == len(cases):
            print(f"[{i + 1}/{len(cases)}] {time.time() - t0:.1f}s", flush=True)

    stages = ["grasp_approach", "grasp_final", "rotary_approach", "rotary_final",
              "spindle_approach", "spindle_final"]
    summary = {}
    for s in stages:
        rows = [r["targets"][s] for r in results.values() if s in r["targets"]]
        reach = [r for r in rows if r["reachable"]]
        pos_ok = [r for r in rows if r.get("pos_only_reachable")]
        summary[s] = dict(
            total=len(rows), reachable=len(reach),
            rate=round(len(reach) / max(1, len(rows)), 4),
            pos_only_reachable=len(pos_ok),
            pos_only_rate=round(len(pos_ok) / max(1, len(rows)), 4),
            pos_err_mm_median=round(float(np.median([r["pos_err_mm"] for r in rows])), 2) if rows else None,
            pos_err_mm_max=round(float(np.max([r["pos_err_mm"] for r in rows])), 2) if rows else None,
            rot_err_deg_median=round(float(np.median([r["rot_err_deg"] for r in rows])), 2) if rows else None,
            failing_cases=[int(cid) for cid, r in results.items()
                           if s in r["targets"] and not r["targets"][s]["reachable"]],
            pos_only_failing_cases=[int(cid) for cid, r in results.items()
                                    if s in r["targets"] and not r["targets"][s].get("pos_only_reachable")],
        )
    out = dict(manifest=args.manifest, cases=len(cases), stages=summary,
               case_results=results, errors=errors, wall_s=round(time.time() - t0, 1))
    out_path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "failing_cases"}
                      for k, v in summary.items()}, indent=1))
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
