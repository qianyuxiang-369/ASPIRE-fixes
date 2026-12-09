# S2 Tabletop Benchmark (Fenglong EdenSim `tabletop_s2`)

ASPIRE integration of the UBTech Cruzr S2 single-workpiece tabletop workstation
(`Fenglong_EdenSim` branch `codex/s2-tabletop-sim-assets`, scene `scene_v6c` / world `iw006`).
This is the real2sim twin of the current real-robot experiment: a fixed-base S2 picks a
95 mm steel casting off a desk, seats it flat on a rotary turntable, re-grasps it, and
inserts it horizontally onto a spindle seat.

## Install

```bash
bash scripts/bootstrap_tabletop_s2.sh
```

The simulator checkout is private and cloned with `gh` when missing
(`third_party/Fenglong_EdenSim`). The venv is the checkout-local
`third_party/Fenglong_EdenSim/.venv-tabletop` (Python 3.12, mujoco 3.16, mink, the harness
installed editable). Dependencies are installed from `/tmp` because the checkout's root
`pyproject.toml` pins `numpy==2.3.5` for the Genesis stack while `tabletop_s2` requires
`numpy==2.5.5`; `MUJOCO_GL=egl` is required on headless hosts.

## Suites and seeds

| Suite | Layouts | Notes |
|---|---|---|
| `front45_20` | 20 | development layouts, front-facing spindle aperture (+/-45 deg) |
| `development` | 20 | wider aperture, rear faces allowed |
| `fresh100` | 100 | held-out evaluation layouts |

One case = one task (`tabletop_s2: `<suite>`:`<case_id>`). The ASPIRE `seed` selects the
`replicate` (0/1/2) of the simulator's `rm2` perturbation model (depth noise, hand-eye,
intrinsics, placement scatter, gripper timing, friction, mass). `sensors="ideal"` disables
the sensor models while keeping the physical draws.

## Run

```bash
# doctor: imports + checkout + one reset
cap-harness doctor --reset --reset-embodiment tabletop_s2 --runtime tabletop_s2

# one episode (LLM-authored program)
cap-harness run --benchmark tabletop_s2 --suite front45_20 --task-id 0 --seed 0 \
    --program examples/tabletop_s2/smoke_program.py

# scripted end-to-end gate (hand-written policy, not the LLM)
MUJOCO_GL=egl third_party/Fenglong_EdenSim/.venv-tabletop/bin/python \
    examples/tabletop_s2/scripted_gate.py --case 0 --replicate 0
```

## Interface

- **Observation**: `s2_head_rgbd` (960x576) and `s2_wrist_d405` (640x480) metric RGB-D with
  calibrated intrinsics and `T_base_cam` (OpenCV axes), plus left-arm proprioception, jaw
  stroke and the wrist 6-DOF F/T reading. Public frame: `base_link` (the robot never moves
  in this model; `chassis_drive` moves the station instead).
- **Action**: 7 left-arm joint targets (position servos at 25 Hz) + normalized gripper
  (public convention 0 = closed, 1 = open; the SH3075 piston travels 0.000 m = pads open
  ~107 mm to 0.012 m = closed ~95 mm, ramping over 0.2-1.0 s per replicate).
- **Extensions** (embodiment `tabletop_s2.`): `look_at`, `navigate_to_pose` (chassis),
  `move_torso` (lifter: height in metres or three joint targets), `reset_torso`,
  `get_base_pose`, `get_task_metadata`, `get_controller_metadata`.
- **IK**: in-process mink over the case's compiled MuJoCo model; only the seven left-arm
  joints are free (waist/lifter/head/right arm/free joint are velocity-frozen).

## Success

Policy-free, from the benchmark's own predicates (`runtime/evaluators.py` ->
`ideal_world.seat_check` -> `friction_world.physical_check_iw005`):

1. **Rotary seating** (latched world-side while the casting is released near the rotary
   seat and at rest): bore/pin engagement, reference carriers, seat depth envelope, clock
   window `[151.12, 183.12] deg`, no pad contact, no unintended station contact.
2. **Spindle insertion** (scored on the final at-rest state): bore engaged, rear face on
   `spindle_nose`, a short pin on a V flank, clock `183.122 +/- 2.415 deg`, no metal
   penetration.

`check_success()` returns `rotary_latched and spindle_ok`; the evidence is stored in
`adapter.success_diagnostics`.

## Known limitations

- **Stance validity**: the pre-flight joint scan placed chassis stances on the line from the
  robot to the target; stances inside the desk footprint are physically blocked (the
  tabletop collides with the torso). Valid stances must keep the base outside the desk
  (table-frame `x <= 0`). Re-validating reachability under that constraint is pending.
- **Scripted gate**: the gripper polarity is fixed (piston 0.000 m = open), the grasp now
  closes symmetrically (16/19 N per pad) and holds through a 0.12 m lift (25/28 N); the
  place/insert stages now switch the chassis stance first. The remaining blocker is the
  **carry transit**: an orientation-constrained lateral move at the carry height fails IK
  mid-path, and joint-space interpolation sweeps through the desk. Next step: port the
  `origin/policy` branch's pure-MuJoCo collision-aware planner (`policy/motion.py`) as a
  left-arm transit planner instead of standing up cuRobo + URDF.
- **No collision-aware planning**: IK is collision-free only by construction of the chosen
  candidates (kinematic contact filter), not by a planner; cuRobo for S2 is not wired.
