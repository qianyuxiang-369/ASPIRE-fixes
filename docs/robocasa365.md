# RoboCasa365

## Setup

```bash
cd /path/to/ASPIRE
scripts/bootstrap_robocasa.sh
source .venv-robocasa/bin/activate
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=device
```

RoboCasa365 runs in `.venv-robocasa` (Python 3.11, `robosuite==1.5.2`, `mujoco==3.3.1`,
`numpy==2.2.5`) so its pins stay isolated from `.venv-libero` and `.venv-robosuite`.
Model services (`sam3`, `contact_graspnet`, `pyroki`, `curobo`) are shared over HTTP.

## Suites and Robot

- Default embodiment: `PandaOmron` (7-DoF Franka arm + Omron mobile base).
- Built-in suites: `atomic_seen` (18 tasks) and `composite_seen` (16 tasks), plus
  dynamic resolution for any registered RoboCasa365 kitchen task by name.
- Cameras: `robot0_agentview_center`, `robot0_agentview_left`,
  `robot0_agentview_right`, `robot0_eye_in_hand`.
- Public frame: `robot0_base` (rooted dynamically at `robot0_link0` so arm kinematics,
  point clouds, PyRoki, and cuRobo stay calibrated even as the mobile base moves).
- Mobile base extensions: `robocasa365.get_base_pose()` and
  `robocasa365.navigate_to_pose(x, y, yaw)` in the episode-start `odom` frame.
  `navigate_to_pose` is a harness-provided closed-loop P servo, not model-written control.
- Coordinated reach: `robocasa365.approach_to_reach(target_pose, tolerance=0.02, max_steps=180)`
  tries the arm alone first, then an ordered set of (base micro-move, torso lift) candidates,
  pre-checking each with IK and re-projecting the target into the new `robot0_base` after every
  platform move (the target is locked in the episode-start `odom` frame before any motion — the
  lifting column carries the frame with it). Diagnostics report the chosen strategy, base/torso
  before-after values and per-attempt residuals. Use it for far handles / high fixtures instead
  of hand-rolling base + torso sequences.
- Torso extension: `robocasa365.move_torso(height_m)` / `robocasa365.reset_torso()` servo the
  Omron base's lifting column (0–0.34 m); high-cabinet work no longer needs a fixed torso.
  Budget them: each servo costs ~20 ticks each way, which a 300-step horizon feels.
  **Frame note**: because `robot0_base` is rooted at `robot0_link0`, and that link rides the
  lifting column, `move_torso` translates the origin of the `robot0_base` frame. Poses and
  point clouds computed before a torso move are expressed in the old origin — after
  `move_torso`, re-read `get_robot_state()` / `get_observation()` and recompute targets
  rather than reusing pre-move coordinates.

## Episode pinning (evaluation reproducibility)

RoboCasa365 scene sampling is not seed-deterministic (fixture/object placement creates
local unseeded `np.random.default_rng()` streams, so the same seed can yield a fridge task in
one run and a sink task in the next). `cap-harness run/run-batch --init-mode saved
--episode-cache DIR` fixes this: the first reset of a (task, seed, split) persists an episode
snapshot (`ep_meta` + model XML + flattened sim state, mirroring the official
`playback_dataset_hdf5.reset_to` restore sequence) and every later reset — including in other
processes — restores that episode bit-for-bit, with a qpos-hash integrity check on every
restore. Each run's `outcome.json` records an `episode_fingerprint` (layout/style ids, language,
fixture refs, qpos and model hashes) for auditing. `--init-mode seeded` resets freshly and is
**not** reproducible for this benchmark.

## Splits

The adapter's `split` follows `robocasa.utils.env_utils.create_env` exactly:
`target` = the ten target kitchens (`layout_and_style_ids = zip(range(1, 11), range(1, 11))`)
with `obj_instance_split="target"`; `pretrain` = the 2500 pretraining kitchens
(`layout_ids/style_ids = -2`) with `obj_instance_split="pretrain"`. Unset keeps the historical
default (`obj_instance_split="target"` over all layouts). Snapshot cache keys include the split,
so different distributions never share episodes.

## Scoring

`outcome.json` carries both criteria: `task_success` (official predicate at program end) and
`success_observed_step` (first control tick that satisfied the official predicate; latched
evaluator-side, never early-terminating and never visible to the running program).

## cuRobo planning failures (diagnosed 2026-12-07)

The v1.0 report's blanket "cuRobo returns planning_failed in kitchen scenes" refines, from the
service log taxonomy plus live probes, into three kinds:

- `no_result` (dominant): start state feasible, every constraint 0.0 — the goal is out of the
  arm-only model's reach (the fixed-torso single-arm ceiling, e.g. high-shelf EEF z ≥ 0.86 in
  `PickPlaceCounterToCabinet`). Mitigated by `move_torso` + a base reposition before planning.
- `start_self_collision` (constant 2.0): the arm's collision-sphere model self-overlaps at deep,
  clutter-interior configurations (the states straight-line interpolation stalls in). Not a
  scene/frame problem — scene collision is 0.0. A short retreat-and-replan recovers.
- `plan_failed` (rare): feasible start and goal, no plan found.

Ruled out by live probes on the seed-51 kitchen scene (39k fused points): point-cloud frame
errors, voxelization, and the robot carve — identity plans, +15 cm lifts, and hold→shelf transits
all succeed through the adapter's scene path. The cuRobo model is arm-only (no Omron chassis
bodies), so base geometry cannot cause self-collision rejections.

## Official demo replay (acceptance scope)

Official datasets ship in LeRobot format (not hdf5); the action layout (`lerobot_utils.py:
ACTION_KEY_ORDERING_HDF5`) is a 12-dim EEF-space OSC vector — position(3), rotation(3),
gripper(1), base(4), control-mode(1) — **not** the adapter's joint-position space, so raw action
replay cannot drive the adapter. The acceptance path is: (a) state-sequence replay (`states` +
`model` + `ep_meta`, the same restore API the episode snapshots use) to verify the official
`_check_success` end-to-end, and (b) extracting the EEF trajectory from demos as reachability
reference poses for the adapter. Download one task's dataset
(`download_datasets.py --tasks <T> --split pretrain --source human`) before the formal run.

## Worker source isolation

Debug workers must not read benchmark source under `third_party/`. Audit worker logs after a
campaign with
`.claude/skills/iterative-debugging/scripts/audit_source_access.py WORKER_LOG ...`.

## Validation

```bash
cap-harness doctor \
  --environment-root "$VIRTUAL_ENV" \
  --expected-environment-name .venv-robocasa \
  --runtime robocasa365 \
  --reset --reset-embodiment robocasa365 --reset-suite atomic_seen --reset-task-id 16 \
  --output validation-artifacts/robocasa365/doctor.json
```
