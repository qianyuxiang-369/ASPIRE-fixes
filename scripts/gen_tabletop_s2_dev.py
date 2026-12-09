"""Generate the tabletop_s2 fixed-robot Dev split (12 cases + dev_smoke_4).

Samples 12 NEW layouts inside the official GPU-verified three-zone feasible regions
(`layouts/fixed_robot_regions_v7.json`: spindle / rotary / workpiece boxes, yaw windows,
min-distance constraints), validates every case by constructing the real ``Plant`` (the
scene must compile and the casting must come to rest on the desk), and asserts ZERO
overlap with the official ``fixed_robot_v7_12.json`` cases.

Output manifests live with the harness package (the upstream checkout is never modified):
  src/cap_harness/tabletop_s2/layouts/tabletop_s2_dev_12.json
  src/cap_harness/tabletop_s2/layouts/tabletop_s2_dev_smoke_4.json   (cases 0-3)

Run (from the repo root, tabletop venv):
  MUJOCO_GL=egl third_party/Fenglong_EdenSim/.venv-tabletop/bin/python \
      scripts/gen_tabletop_s2_dev.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from cap_harness.tabletop_s2.adapter import _load_runtime, scene_path, tabletop_root  # noqa: E402

SEED = 20261210
N_CASES = 12
SMOKE_IDS = (0, 1, 2, 3)
MIN_DIST = {
    ("rotary", "spindle"): 0.190,
    ("workpiece", "rotary"): 0.135,
    ("workpiece", "spindle"): 0.180,
}
# Zero-overlap floor against the official fixed_robot_v7_12 cases.
OFFICIAL_MIN_SEP_M = 0.020
OFFICIAL_MIN_YAW_SEP_DEG = 5.0
BACKGROUNDS = ("ribbed", "surveyed", "shelves")
LIGHTINGS = ("side", "diffuse", "dim", "backlit", "bright")


def sample_zone(rng, zone):
    x = rng.uniform(*zone["x"])
    y = rng.uniform(*zone["y"])
    yaw = rng.uniform(*zone["yaw_deg"])
    return x, y, yaw


def ok_distances(pick):
    for (a, b), minimum in MIN_DIST.items():
        pa = pick[a][:2]
        pb = pick[b][:2]
        if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) < minimum:
            return False
    return True


def photometry(rng, official):
    p = [c["layout"]["photometry"] for c in official]
    out = {}
    for key, values in {
        "ambient": [x["ambient"] for x in p],
        "head_diffuse": [x["head_diffuse"] for x in p],
        "key_diffuse": [x["key_diffuse"] for x in p],
        "fill_diffuse": [x["fill_diffuse"] for x in p],
        "key_azimuth_deg": [x["key_azimuth_deg"] for x in p],
        "key_elevation_deg": [x["key_elevation_deg"] for x in p],
        "key_distance_m": [x["key_distance_m"] for x in p],
        "fill_azimuth_deg": [x["fill_azimuth_deg"] for x in p],
        "fill_elevation_deg": [x["fill_elevation_deg"] for x in p],
    }.items():
        out[key] = float(rng.uniform(min(values), max(values)))
    out["tint"] = [1.0, float(rng.uniform(0.94, 1.0)), float(rng.uniform(0.905, 0.998))]
    out["cast_shadow"] = True
    return out


def facing_fit(official):
    """Least-squares plane fit of the (policy-side, runtime-unread) facing-robot angle.

    ``spindle_offset_from_facing_robot_deg`` is metadata recorded by the official
    generator; the runtime never reads it. We fit facing = f(spindle x, y) from the 12
    official cases so generated cases carry a consistent value.
    """
    rows, targets = [], []
    for case in official:
        sx, sy, syaw = case["layout"]["stations"]["spindle"]
        facing = syaw + case["layout"]["spindle_offset_from_facing_robot_deg"]
        rows.append([1.0, sx, sy])
        targets.append(facing)
    coefficients, *_ = np.linalg.lstsq(np.asarray(rows), np.asarray(targets), rcond=None)
    return coefficients


def distinct_from_official(pick, official):
    """Zero-duplicate rule: a station is a duplicate only if BOTH its position (< 2 cm)
    AND its yaw (< 5 deg) match an official case."""
    for case in official:
        stations = case["layout"]["stations"]
        for key, official_xyz in (
            ("spindle", stations["spindle"]),
            ("rotary", stations["rotary"]),
        ):
            x, y, yaw = pick[key]
            if (
                math.hypot(x - official_xyz[0], y - official_xyz[1]) < OFFICIAL_MIN_SEP_M
                and abs(yaw - official_xyz[2]) < OFFICIAL_MIN_YAW_SEP_DEG
            ):
                return False
        if (
            math.hypot(pick["workpiece"][0] - case["x_m"], pick["workpiece"][1] - case["y_m"])
            < OFFICIAL_MIN_SEP_M
            and abs(pick["workpiece"][2] - case["yaw_deg"]) < OFFICIAL_MIN_YAW_SEP_DEG
        ):
            return False
    return True


def validate_with_plant(case):
    """Build the real Plant for this case: the scene must compile and the casting rest."""
    import time

    runtime = _load_runtime(tabletop_root())
    started = time.time()
    plant = runtime[0].Plant(scene_path(tabletop_root()), dict(case), replicate=0, sensors="ideal")
    try:
        for _ in range(125):  # 1.25 s: let the casting settle on the desk
            plant.advance(5)
        disk = np.asarray(plant.data.body("workpiece").xpos, float)
        velocity = float(np.linalg.norm(plant.data.qvel[plant.model.joint("workpiece_free").dofadr[0]:
                                        plant.model.joint("workpiece_free").dofadr[0] + 6]))
        z = float(disk[2])
        print(f"    plant: build+settle {time.time() - started:.1f}s rest_z={z:.3f} |v|={velocity:.4f}",
              flush=True)
        if not (0.70 < z < 0.90):
            raise ValueError(f"casting rest height {z:.3f} m off the desk")
        if velocity > 0.05:
            raise ValueError(f"casting still moving (|v|={velocity:.3f} m/s)")
        if not (0.0 < float(disk[0]) < 1.0 and -0.6 < float(disk[1]) < 0.2):
            raise ValueError(f"casting outside the desk plane at {disk[:2]}")
    finally:
        plant.close()
    return disk


def main() -> int:
    root = tabletop_root()
    regions = json.loads(
        (root / "tabletop_s2" / "layouts" / "fixed_robot_regions_v7.json").read_text()
    )["regions_table_m"]
    official = json.loads(
        (root / "tabletop_s2" / "layouts" / "fixed_robot_v7_12.json").read_text()
    )["cases"]
    rng = np.random.default_rng(SEED)
    fit = facing_fit(official)
    cases = []
    attempts = 0
    while len(cases) < N_CASES:
        attempts += 1
        if attempts > 200:
            print("generation exhausted its attempt budget", flush=True)
            return 1
        pick = {name: sample_zone(rng, regions[name]) for name in regions}
        if not ok_distances(pick) or not distinct_from_official(pick, official):
            continue
        spx, spy, spyaw = pick["spindle"]
        facing = float(np.dot(fit, [1.0, spx, spy]))
        case = {
            "id": len(cases),
            "x_m": round(pick["workpiece"][0], 5),
            "y_m": round(pick["workpiece"][1], 5),
            "yaw_deg": round(pick["workpiece"][2], 2),
            "face": "front",
            "light_seed": int(rng.integers(1, 2**31 - 1)),
            "layout": {
                "order": "tabletop_s2_dev",
                "stations": {
                    "rotary": [round(pick["rotary"][0], 5), round(pick["rotary"][1], 5),
                               round(pick["rotary"][2], 2)],
                    "spindle": [round(spx, 5), round(spy, 5), round(spyaw, 2)],
                },
                "spindle_offset_from_facing_robot_deg": round(facing - spyaw, 3),
                "staging_mm": [round(float(rng.uniform(-5.0, 5.0)), 2),
                               round(float(rng.uniform(-5.0, 5.0)), 2)],
                "background": str(rng.choice(BACKGROUNDS)),
                "lighting": str(rng.choice(LIGHTINGS)),
                "appearance_seed": int(rng.integers(1, 2**31 - 1)),
                "photometry": photometry(rng, official),
            },
        }
        try:
            disk = validate_with_plant(case)
        except Exception as exc:  # noqa: BLE001 - resample invalid layouts
            print(f"  case {case['id']} rejected by Plant validation: {exc}", flush=True)
            continue
        cases.append(case)
        print(f"  case {case['id']}: wp=({case['x_m']:.3f},{case['y_m']:.3f},"
              f"{case['yaw_deg']:.1f} deg) rot={case['layout']['stations']['rotary']} "
              f"sp={case['layout']['stations']['spindle']} rest_z={disk[2]:.3f}", flush=True)

    out_dir = ROOT / "src" / "cap_harness" / "tabletop_s2" / "layouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "name": "tabletop_s2_dev_12",
        "description": (
            "12 newly sampled dev layouts inside the official GPU-verified fixed-robot "
            "three-zone feasible regions (scene_v7, base=(0,0,0) locked); Plant-validated, "
            "zero overlap with fixed_robot_v7_12.json"
        ),
        "seed": SEED,
        "fixed_base": True,
        "regions_table_m": regions,
    }
    (out_dir / "tabletop_s2_dev_12.json").write_text(
        json.dumps({**meta, "cases": cases}, indent=1, ensure_ascii=False) + "\n"
    )
    (out_dir / "tabletop_s2_dev_smoke_4.json").write_text(
        json.dumps(
            {
                **meta,
                "name": "tabletop_s2_dev_smoke_4",
                "description": (
                    "Fixed 4-case smoke split (ids 0-3) of tabletop_s2_dev_12; the policy "
                    "smoke budget runs only on these cases"
                ),
                "cases": [c for c in cases if c["id"] in SMOKE_IDS],
            },
            indent=1,
            ensure_ascii=False,
        ) + "\n"
    )
    print(f"dev split written: {len(cases)} cases (smoke ids {SMOKE_IDS}) -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
