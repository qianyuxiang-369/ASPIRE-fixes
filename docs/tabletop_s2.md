# S2 Tabletop Benchmark (Fenglong EdenSim `tabletop_s2`)

ASPIRE integration of the UBTech Cruzr S2 single-workpiece tabletop workstation
(`Fenglong_EdenSim` branch `codex/s2-tabletop-sim-assets`, scene `scene_v7` / world `iw006`).
This is the real2sim twin of the current real-robot experiment: a fixed-base S2 picks a
95 mm metal casting off a desk, seats it flat on a rotary turntable, re-grasps it, and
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
`numpy==2.5.5`. Use `MUJOCO_GL=egl` on headless hosts.

## Suites and seeds

| Suite | Layouts | Notes |
|---|---|---|
| `dev_smoke_4` | 4 | fixed-base development cases 0–3 from the packaged Dev set |
| `dev12` | 12 | fixed-base development layouts |
| `fixed_robot_v7_12` | 12 | upstream fixed-base evaluation layouts |
| `fixed_robot_v7_success4` | 4 | selected upstream examples for engineering checks |
| `front45_20` | 20 | development layouts, front-facing spindle aperture (+/-45 deg) |
| `development` | 20 | wider aperture, rear faces allowed |
| `fresh100` | 100 | held-out evaluation layouts |

Each layout defines one task (`tabletop_s2:<suite>:<case_id>`). The ASPIRE `seed` selects the
`replicate` (0/1/2) of the simulator's `rm2` perturbation model (depth noise, hand-eye,
intrinsics, placement scatter, gripper timing, friction, mass). `sensors="ideal"` disables
the sensor models while keeping the physical draws.

## Run

```bash
source third_party/Fenglong_EdenSim/.venv-tabletop/bin/activate
export MUJOCO_GL=egl
cap-harness doctor --reset --reset-embodiment tabletop_s2 --runtime tabletop_s2

# Public observation and motion tools only. Requires the local SAM3 service.
cap-harness run --benchmark tabletop_s2 --suite dev_smoke_4 --task-id 0 --seed 1 \
    --no-videos --program examples/tabletop_s2/pregrasp.py

# Joint grasp/placement preview and guarded rotary attempt
cap-harness run --benchmark tabletop_s2 --suite dev_smoke_4 --task-id 1 --seed 1 \
    --no-videos --program examples/tabletop_s2/rotary_transfer.py

# Phase 2 public assembly policy, one realistic replicate per layout.
python scripts/s2_tabletop_regression.py validation-artifacts/s2-check --seed 0

# Separate engineering check with privileged diagnostics and ideal sensors
python examples/tabletop_s2/fixed_robot_gate.py --case 0 --replicate 0 --stop-above-pins
```

The [pregrasp example](../examples/tabletop_s2/pregrasp.py) stops with open jaws at a
hover target 42 mm above the observed box center. Inspect `result.stage` in
`source/program-result.json` for `pregrasp_reached` and check the motion results.
The benchmark's full assembly score remains false at this point.

### Casting localization

For S2 whole-workpiece queries such as `silver metal disk`, `localize_object` projects
the provider's ranked masks from a single RGB-D observation until it finds a plausible
box. Both larger PCA dimensions must be 70–135 mm and the smallest at most 45 mm.
These are broad development filters for the 95 mm casting. They do not establish object
identity, center accuracy or the rotational alignment of a circular part. Partial views
and depth outliers can fail this check.

When all masks fail, the tool reports the highest-ranked mask's failure. A rejected
box returns `perception_failed` with `reason=casting_size_mismatch` and measured
`extents_m` in descending order. Retry with a descriptive query or a different view
before computing motion targets. Use `segment_text` for individual features and
partial masks. Fixture localization and other embodiments retain the top-mask behavior.

### Joint grasp and rotary planning

Call `tabletop_s2.plan_rotary_grasp(loc.point_cloud)` with an open gripper and a fresh
casting localization in `base_link`. Keep both the casting and the empty rotary face
visible to the head camera. The tool reads the encoder configuration and RGB-D images
and issues no commands. Both stereo cameras discard isolated depth returns without a
consistent adjacent sample.

The [feature estimator](../src/cap_harness/tabletop_s2/rotary_vision.py) measures the
table height around the casting and matches the curved ribs to estimate its heading.
It locates the horizontal rotary face, center guide, eccentric pin and two support
posts from the head cloud. It uses the guide to identify the three lower landmarks,
fits their centers together, and refines the angle from the two supports when both
are well sampled. Missing or inconsistent features can reject the plan before IK.

The [planner](../src/cap_harness/tabletop_s2/rotary_planner.py) pairs eight jaw headings
with B1 (183.1216°) and B2 (151.1216°). It ranks the pairs by deviation from the
nominal grasp and required part rotation, then returns the first passing pair.
It reuses the pick and lift checks across the two placements for each heading.
Each preview uses the existing 10-DoF drivers, a fixed initial scene and a rigid
TCP-to-casting transform. Free moves use observed clearance checks. During grasp,
breakaway and seating the preview checks motion feasibility only. It requires at
least 0.005 rad of arm joint travel to each limit at the above-pin and seating
targets to allow for contact deflection during withdrawal.

On success, `targets` contains TCP poses in `base_link`, and `tcp_from_disk` describes
the predicted attachment. `rejected` counts failed attempts by stage and reason.
If the direct pairs fail after a feasible lift, the planner can split a turn
of more than 25° and up to 95° across two grasps. It tries an intermediate turn
of 35°, 30° or 40° on the original footprint. It rotates the observed casting
points, computes a new attachment and checks the withdrawal and second transfer
before returning the plan. An exhausted search returns `ok=False`,
`reason=no_feasible_grasp` and no targets. RRT timeouts can take over a minute.

**Execute the optional `intermediate` plan first.** Its `above_pins` target is
34 mm above the original table location. Approach its `seat` target 3 mm above
the table with the jaws closed. Check wrist load and tracking before opening,
then move to `withdraw` and `retreat` with open jaws. The outer plan assumes
the casting has settled at the predicted location. This additional grasp
precedes rotary seating and does not count toward the post-rotary lift milestone.

The [transfer example](../examples/tabletop_s2/rotary_transfer.py) rechecks free paths
against new observations at execution time. It checks the jaw position and records
a wrist force baseline 34 mm above the estimated seat. It rotates sensor readings
into the base frame before subtracting the baseline. For the 17 mm setback grasp
it starts with an empirical correction of 1.5 mm along the jaw axis, 1 mm along
the feed axis and −0.5° in yaw, calibrated on development case 1.

Near the 20 mm guide the example advances in 1 mm increments. A force change
above 4.5 N or vertical tracking error above 1 mm stops descent. An early
obstruction triggers withdrawal to 24 mm and a lateral search guided by the
contact reaction, limited to six positions within 4 mm of the nominal center.
For a lower obstruction the example returns to 15 mm and tries a different
heading about the shifted center, with at most five headings in total. Release requires
reaching the 3.8 mm gap with force change at most 3.5 N. These are development
thresholds. `result.stage == "released"` only confirms that the jaws opened.
Check `rotary` in `evaluation/success_diagnostics.json` for stable seating.

The force threshold is checked after each line move. It cannot cap the force
during the move. In the seed 1 development run, case 0 reached a 5.7 mm target
gap during the search and recorded a maximum sampled change of 28.0 N before
withdrawing with the casting. Case 1 passed the stable rotary check with a
0.114 mm lateral error and 0.130° clock error. These are simulation results on
development layouts, including the case used for calibration.

## Phase 2 assembly

The [assembly policy](../examples/tabletop_s2/assembly.py) uses the public
`tabletop_s2` tools. Run with the local SAM3 provider and the default realistic
sensor model. Layout IDs are sparse. Changing the seed changes the perturbation
replicate, so record both the ID and seed for comparisons.

The [regression runner](../scripts/s2_tabletop_regression.py) freezes the
policy, the harness source tree and the runner in a new directory. Each
worker verifies the snapshot before running. The simulator checkout, assets,
provider service and Python environment remain external dependencies. Run
these commands in the Tabletop simulator environment with ASPIRE on the Python path.

```bash
cap-harness run --benchmark tabletop_s2 --suite fixed_robot_v7_success4 \
    --task-id 1 --seed 0 --no-videos --program examples/tabletop_s2/assembly.py

# Four development layouts, three perturbation replicates, 12 episodes
python scripts/s2_tabletop_regression.py validation-artifacts/s2-dev \
    --suite fixed_robot_v7_success4 --all-seeds --workers 4

# All 12 layouts, three replicates, 36 episodes
python scripts/s2_tabletop_regression.py validation-artifacts/s2-full \
    --suite fixed_robot_v7_12 --all-seeds --workers 4
```

Use `--summarize-only` with the same suite and seeds to repeat aggregation.
The runner exits with code 1 on any failed program or strict score. Inspect
`summary.json` for the strict counts, `policy_ok` and disagreements. An older
batch with no snapshot has a null `source_sha256`. The planner resets the RRT
seed on every call, but concurrent CPU load can change which search finishes
before its deadline. The `planning` fields count log messages (including
previews) separately from the step counts of executed transfers. Use
`--workers 1` to investigate a timeout in isolation.

### Recording a fixed-base episode

The [video script](../scripts/s2_tabletop_video.py) runs the assembly policy
in a dedicated process and saves the simulator trajectory at 25 Hz. It
renders the MP4 afterwards with a moving inspection camera. The view, lighting,
background and approximate stage labels are for playback only. The pass label
comes from the finalized strict score. Use a new capture directory for each
run. The directory retains the compiled world and can be rendered again without
rerunning the policy. Rendering requires MuJoCo, Pillow, imageio-ffmpeg and
DejaVu Sans.

```bash
MUJOCO_GL=egl python scripts/s2_tabletop_video.py validation-artifacts/s2-clip --case 8 --seed 0
MUJOCO_GL=egl python scripts/s2_tabletop_video.py validation-artifacts/s2-clip --render-only
```

Recorded v5 demonstrations are available for
[layout 8, seed 0](../reports/s2_tabletop/videos/s2-case08-seed0.mp4) and
[layout 0, seed 2](../reports/s2_tabletop/videos/s2-case00-seed2.mp4).
The recording runs are independent of the regression.

### Planning and execution

1. Estimate casting, rotary and spindle poses from the live head depth image.
   Rank reachable grasps using the observed poses and downstream regrasp IK.
   The selected candidate contains the checked slide targets. A separate call
   to `plan_slide_back_down` can request a standalone preview. The open-hand
   sweep checks the casting CAD against the pads, carriages and housing.
   Pass the observed `table_z_m` to the grasp planner to combine the support
   ring with the bottom of the fitted part. A low ring can lower the estimated
   plane by at most 0.5 mm. Without a ring the planner uses the part bottom.
   It projects both open metal backplates onto the vertical axis. Below 4 mm
   of predicted clearance it raises the grasp to provide at least 4.5 mm over
   the estimated plane, or skips the candidate if the geometry is unreliable.
   This is a planning margin. Actual tracking and hand-eye errors can exceed it.
   When a spindle pose is supplied, the planner also screens rotary descent
   against the spindle nose and upright. Both picks use the two broad rim
   sectors centered at −3.12° and 176.88° with a half-width of 20°.
   Direct planning prefers a 160 mm rotary transfer height. When that search
   fails, up to six saved lift configurations can be checked again at 120 and
   90 mm. Each attempt starts from the lift and checks the new path.
   On a clearance-checked line with a payload, a failed IK solve or a joint
   jump above 0.10 rad triggers a midpoint retry. The driver allows two
   levels of subdivision and up to 12 extra waypoints per line. Both halves
   must pass the same joint limits, jump test and dense collision checks.
   When a direct regrasp fails on both seated branches, the planner tries
   [alternative elbow and wrist seeds](../src/cap_harness/tabletop_s2/branch_ik.py).
   A transit can use these seeds after IK failure or a goal collision. Full
   motion planning and collision validation still apply. For each candidate,
   `downstream` identifies the first successful endpoint screen as `direct`,
   `alternate` or `desk_switch`. For the latter two, the branch counts are
   binary feasibility indicators. A positive screen does not establish that
   a complete path exists. `no_downstream_regrasp_ik` means all screened
   routes failed for the observed geometry and available seeds.

   If direct delivery fails after the downstream check, `plan_desk_turn`
   tries an intermediate rotation on the original footprint first, then
   clear shifted tabletop spots (`_desk_spots`, `>= 135 mm` from rotary and
   `>= 175 mm` from spindle) with the part level at release. It pre-screens
   `seat` / `above_pins` joint margins and transfer endpoints before running
   up to eight joint previews (at most two per spot/heading pair), with up
   to four candidate second grasps per pair and a 150 mm transfer-height
   retry on margin/collision blocks. The preview includes both approaches
   and lifts, desk placement, open-jaw withdrawal and the second loaded
   transfer down to the rotary seat (allowing coupled 10-DoF retry on
   joint-margin blocks during second delivery and post-lift `plan_rotary_placement`,
   while keeping initial `compute_grasp_candidates` direct screening on the
   locked-lifter path so nominal picks retain full joint margin). The
   `second` and `rotary` results describe that preview. During execution
   `preferred_grasp=[feed_deg, tilt_deg]` prioritizes the second grasp only
   after a fresh observation. All feasibility checks run again. Before
   contact descent, `assembly.py` levels the measured post-lift casting
   orientation at `above_pins`; `place_on_desk` applies bounded wrist-moment
   RCC leveling (`<= 3.0°`) and lateral compliance (`<= 3.5 mm`) on rim
   contact while enforcing measured depth (`<= 2.5 mm`), axial (`<= 10 N`)
   and lateral (`<= 5 N`) load limits, tracking error and five consecutive
   support samples before release. A fresh depth fit seeded by `desk_prior`
   must confirm the new pose. If that fails, the policy retreats with
   clearance checking and relocalizes with `desk_prior` before falling back
   to an unseeded search. A second grasp always needs a new plan.
2. Record the empty `verify_grasp().force_world_N` at hover. Pass this vector
   as `tare_force_N` after breakaway and again after lifting. Jaw stroke alone
   cannot establish payload weight. Refresh the TCP-to-part transform with
   `estimate_in_hand_pose` and replan from the measured grasp.
3. Align the part and fixture using paired depth measurements. Force control
   samples the wrist and encoders every 10 ms, with five audited 2 ms simulator
   steps per tick. Rotary alignment permits 12 observations with a 0.30 mm
   threshold. The spindle's 4.5 mm entry band starts settling. Both fixtures
   require a final estimated gap between −4 and 2.2 mm and three consecutive
   support measurements after the last adjustment. Rotary checks axial
   support and lateral load. Spindle checks the increase in vertical support.
   At shallow supported rotary contact (estimated gap above 1.2 mm), the
   controller can counter accumulated tangential drift above 0.15° about
   the eccentric pin, 39.5 mm off center. It excludes prior discrete pin
   searches from the correction. It multiplies drift by −3.25 and caps the
   resulting correction at 1.2° over 80 ticks. For a positive gap up to
   1.2 mm, only excursions over 0.5° are unwound, up to 0.8°. For a loaded
   face with nonpositive estimated gap the controller can instead take up
   play along the measured drift, up to 0.75° above a 0.08° dead band.
   Lateral load above 4 N or axial load above 5 N stops this adjustment.
   The controller still requires the final depth and support checks.
   Inside `confirm_support`, if sustained axial support (`>= 1.0 N`) is
   blocked only by moderate residual lateral preload (`2.5–7.5 N`) after
   15 ticks, bounded lateral preload relief is applied before re-checking
   support. `pin_pivot_deg` records the commanded change. Only post-release
   evaluation measures the final clock error against the strict window.
   A failed check leaves the gripper command unchanged. Inspect `released`
   separately if withdrawal fails.
   For held clearance checks in `TransitPlanner`, the casting sidewall
   self-mask extends to 11 mm strictly for points `>= 1 mm` above the
   casting's bottom face (preserving the supporting desk/fixture surface),
   and `FixedRobotDrivers._measured_start` projects tiny servo gravity droop
   (`<= 4 mrad`, still well under the 30° hard limit) back onto the 29.5°
   lifter command cap before validating both poses.
4. Verify the released part against seated and raised pose hypotheses. A positive
   rotary check enables a second pick jointly planned with the spindle entry.
   The policy updates the grasp again before insertion. Rotary accepts B1 and
   B2, while the spindle requires B1. Head and wrist fits are evaluated
   independently. If the final spindle view is missing or contradictory,
   the empty gripper may retreat once for another view. This cannot trigger
   another insertion.

   When no direct path survives, `plan_rotary_regrasp(..., desk_pose=...)`
   can use the vacated casting footprint to switch to the opposite broad
   sector. It checks the rotary lift, placement, open withdrawal, desk pick,
   loaded transfer and B1 insertion. A returned `desk_switch` contains a
   preview. After a confirmed release, the policy requires a fresh depth
   fit within 15 mm of the target and a new spindle-compatible pick plan.
   The measured attachment after the last lift drives the insertion plan.
   A missing observation, failed release or failed replan stops the sequence.

Use `source/program-result.json` for the policy's first failed stage and
`trace/calls` for individual tool outputs. The evaluator in
`evaluation/success_diagnostics.json` independently records `pick_lift_ok`,
`rotary`, `regrasp_lift_ok`, `spindle`, and `strict_score`. A successful program
execution only means the script ran. Check each milestone and the strict score
even if the controller reports a successful release.

The evaluator keeps the last 48 released samples near the rotary fixture in
`rotary_samples` for post-run diagnosis. Check `in_window`, `at_rest`, support,
clock error and consecutive sample count together. The policy cannot read this
audit. A small encoder-estimated gap alone cannot prove a strict rotary seat.
After aggregation, run `python scripts/s2_tabletop_audit.py validation-artifacts/s2-dev`
to list policy disagreements, constraint failures and reference-only rotary
seats. The clock counts use the retained samples with stationary, unloaded
jaws and positive rotary support. They describe the last part of a trial,
so always use the original evaluator for milestone decisions.

The [earlier 36-episode regression report](../reports/s2_tabletop/2026-12-16-joint-36.md)
recorded the `v5` baseline (`7/36` strict, 11 active episodes). The latest
[frozen 36-episode multi-grasp regression report](../reports/s2_tabletop/2026-12-16-multigrasp-v9.md)
(`v9`, `fixed_robot_v7_12`, seeds 0–2) passes **10/36** strict (`M1=18, M2=13, M3=12, M4=11`)
with 18 active episodes, zero regressions against `v5`, and `0.0 N` peak unintended
station contact across all 36 runs. Both layout 11 clock failures (`seed 0` and `seed 2`)
and `seed 1` layout 4 now pass strict scoring, and `seed 0` layout 5 completes the
first verified physical desk-turn placement, release, fresh relocalization and
second-grasp weight check at `0.0 N` unintended contact (stopping on second lift
clearance). Full end-to-end strict completion through a desk turn remains open.

### Generated policy evaluation

The [agent bridge](../src/cap_harness/tabletop_s2/policy_agent.py) builds a
prompt from the public registry without resetting the simulator. Supply a
callable taking that prompt and returning Python source. Use
`generate_policy(generate, directory)` to save a single response with its
prompt and hashes, then pass the returned path to the regression runner with
`--policy`. Use `evaluate_generated_policy(generate, directory, task_id=1, seed=0)`
for a single simulator run with the turn recorded in `trace/model/turns.jsonl`.
The bridge does not select a model or contact a provider itself. The program
validator and tool allowlist apply. Run untrusted code only in an isolated
environment. Report generated policies separately from the hand-written L2 policy.

## Interface

- **Observation**: `s2_head_rgbd` (960x576) and `s2_wrist_d405` (640x480) metric RGB-D with
  calibrated intrinsics and `T_base_cam` (OpenCV axes), plus left-arm proprioception, jaw
  stroke and the wrist 6-DOF F/T reading. Public frame: `base_link` (the robot never moves
  in this model; `chassis_drive` moves the station instead).
- **Action**: 7 left-arm joint targets (position servos at 25 Hz) + normalized gripper
  (public convention 0 = closed, 1 = open; the SH3075 piston travels 0.000 m = pads open
  ~107 mm to 0.012 m = closed ~95 mm, ramping over 0.2-1.0 s per replicate).
- **Extensions** include `tabletop_s2.look_at`, `get_wrist_wrench`, `get_torso_state`,
  `plan_rotary_grasp`, `transit_10dof` and `move_line_10dof`. Chassis navigation is disabled
  in fixed-base suites.
- **Planning** supports the seven left-arm joints alone or coordinated motion with the
  three lifter joints. The 10-DoF transfer planner checks RGB-D obstacles and accepts a
  current payload pose for held motion. The straight-line tool checks clearance by default.

## Success

The adapter uses the upstream seat evaluators. The rotary seat accepts two discrete
alignment angles near 151.12° and 183.12°. The spindle requires engagement, face contact,
proper clocking and stable release. Mobile suites require both seat checks.

Fixed-base scoring additionally checks a held lift of at least 100 mm, a second lift
of at least 75 mm after rotary seating, zero unintended station contact, a stationary
base, torso pitch within 30° and a parked right arm. See
[`check_success`](../src/cap_harness/tabletop_s2/adapter.py) and the run's
`evaluation/success_diagnostics.json` for per-stage evidence.

## Known limitations

- The mobile reachability scan includes chassis stances inside the desk footprint.
  Its kinematic results do not establish collision-free reachability.
- The earlier `rotary_transfer.py` example assumes horizontal surfaces, a rigid attachment per grasp,
  and a stationary table. The second pick uses the predicted casting pose without
  a fresh fit after release. Slippage, occlusion, depth bias and rib ambiguity can
  invalidate a preview. The example stops after the rotary attempt. It does not
  implement the post-rotary lift or spindle insertion.
- The Phase 2 policy can stop at a blocked pilot, excess lateral force, or
  insufficient depth evidence. IK feasibility and the nominal CAD sweeps
  cannot guarantee successful contact under calibration error and slip.
  The bounded desk search does not cover multi-turn staging or different
  desk footprints. Search exhaustion cannot establish kinematic infeasibility.
  Camera calibration error can exceed the strict rotary clock window even
  when the visible part looks flush. Verify results across layouts and replicates.
