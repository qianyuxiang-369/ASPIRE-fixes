# RoboDojo

## Provisioned (2026-12-07)

Code and assets live under `third_party/RoboDojo` (Isaac Sim 5.1 stack, isolated
from the MuJoCo-based `.venv-*` environments):

| Item | Value |
| --- | --- |
| Repo | `third_party/RoboDojo`, commit `a2bf7a7` (2026-12-04). `install.sh` syncs submodules with `--remote`: XPolicyLab (`+2efa701`, ahead of its recorded gitlink) and third_party/curobo (`+895c651`, ahead of gitlink) track their remote `main` tips, while only `third_party/IsaacLab` (`afca7b09`) matches the recorded gitlink |
| Assets | HF dataset `RoboDojo-Benchmark/RoboDojo` revision `7289160`, asset version `2026.12.01`; sparse LFS cache at `.cache/robodojo_assets_repo`, worktree at `third_party/RoboDojo/Assets` (Robots/Object/Material/Eval_Layout + Background/Room/Sensor/Traj) |
| Env | conda env `RoboDojo` (`/workspace/.conda/envs/RoboDojo`): Python 3.11, `isaacsim==5.1.0.0`, `isaaclab==0.54.3` (editable, from the IsaacLab fork), `torch==2.7.0+cu128`, curobo editable from the curobo fork |
| Embodiment configs | `utils/update_embodiment_config_path.py` executed; franka and x5 `curobo.yml` point at this checkout |
| System deps | `git-lfs`, `libvulkan1`, `mesa-vulkan-drivers`, `vulkan-tools`, and **`libglu1-mesa`** (+ `libxi6`, `libxmu6`) installed on host. `libGLU.so.1` is mandatory: without it Kit boots into a segfault in `rtx.neuraylib`/`librtx.scenedb` during renderer startup (verified: bare `AppLauncher` headless boot segfaults and is fixed by `apt install libglu1-mesa`) |

Installed with the official `scripts/install.sh -i`, `scripts/init_assets.sh`,
and `utils/update_embodiment_config_path.py`. `PIP_CACHE_DIR`/`TMPDIR` were
redirected to `.cache/robodojo/` so `/root` and `/tmp` stay free.

## Usage

```bash
conda activate RoboDojo
```

`OMNI_KIT_ACCEPT_EULA=YES` is baked into the conda env (`conda env config vars`),
so activation brings it automatically. It is still required when invoking
`/workspace/.conda/envs/RoboDojo/bin/python` directly without activating —
the harness adapter must set it explicitly at service level.

- Update assets: `bash scripts/init_assets.sh --update` (pulls HF revision `main`,
  re-materializes, verifies the four required subdirs).
- Upstream updates code and assets together (e.g. the 2026-12-01 "RoboDojo
  Verified" release pinned assets to commit `7289160`); when pulling newer code,
  also update assets, then re-run `utils/update_embodiment_config_path.py`.
- `scripts/install.sh --from <step>` resumes a failed install by step
  (`system|conda|base_deps|submodules|isaacsim|isaaclab|curobo`).

## Validation (2026-12-07)

- `torch 2.7.0+cu128`, `torch.cuda.is_available() == True` (H100 80GB)
- `isaacsim` import ok, `isaaclab 0.54.3` import ok, curobo import ok
- Asset subdirs verified by `init_assets.sh`; `ASSET_VERSION.json` = `2026.12.01`

Task discovery: the five capability dimensions carry **42 base tasks + 12
`*_random` generalization variants = 54 runnable configs**
(`stack_bowls` .. `stack_bowls_random`, `push_T`/`push_T_random`,
`play_Xylophone` etc. keep upstream casing). CPU acceptance (no GPU needed):

    conda run -n RoboDojo python -m pytest tests/test_robodojo.py \
        tests/test_robodojo_run.py tests/test_environments.py tests/test_doctor.py
    conda run -n RoboDojo ruff check src/cap_harness tests
    conda run -n RoboDojo cap-harness doctor --runtime robodojo --unit

`tests/test_robodojo.py` (33 tests) covers registry/codec/lifecycle/planning
with an `env_factory` fake (no Isaac Sim); `tests/test_robodojo_run.py` proves
the `run_program` wiring (in-process planner, `cam_head` default, close after
artifact finalization). GPU smoke (script mode — Kit is unreliable under pytest
capture; check `nvidia-smi` first, other sessions share the H100):

    conda run -n RoboDojo python tests/test_robodojo_smoke.py

### GPU e2e status: blocked by machine-level Kit boot instability (2026-12-07)

The smoke test is **not yet passing on this server**: Isaac Sim 5.1's Kit
runtime segfaults during renderer startup. Evidence from ~19 boot attempts:

- Crash is in `librtx.scenedb.plugin.so` / `libcarb.scenerenderer-rtx.plugin.so`
  (startup/shutdown race), before any RoboDojo or harness code runs.
- Reproduced with a bare `AppLauncher` (no adapter code) and with native
  `isaacsim.SimulationApp`; same experience file and identical 285-extension
  boot list in the one successful attempt vs the crashes.
- Exactly 1 attempt reached the READY state (immediately after installing
  `libglu1-mesa`). Per its Kit log it rode the 63-frame `_wait_for_viewport`
  timeout to `Simulation App Startup Complete`, and `SimulationApp.close()`
  exited cleanly (`crash=False`); what hung was the Python **interpreter exit**
  (Kit leaves non-daemon threads), which is why the smoke script hard-exits
  via `os._exit`. Every other attempt dies at boot, in
  `_wait_for_viewport`/renderer init. Crashed runs hang writing breakpad dumps
  to the JuiceFS conda env and must be killed.
- Ruled out: pytest, adapter/config code, camera/video/kit flags, multiGPU,
  stack ulimit, `user.config.json`, Kit caches, leftover GPU orphans
  (clean-GPU attempts still crash), iray/MDL extensions.
- Upstream `scripts/eval_policy.sh` itself retries `rc=139` (SIGSEGV) up to
  `ROBODOJO_MAX_BASH_RETRIES=10` times — boot fragility is expected upstream,
  though not at this failure rate.

Suspected cause (refined after a container library audit, 2026-12-08):
**driver 595.91.07 (CUDA 13.2, NVIDIA Open Kernel Module — kernel side seen
via `/proc/driver/nvidia/version`) is far newer than Isaac Sim 5.1's supported
driver line** (~570/580). The graphics stack inside this container is already
fully mounted: `/usr/lib64/libnvidia-glcore.so.595.91.07`,
`libnvidia-eglcore`, EGL/GLX vendor libs, and `/etc/vulkan/icd.d/nvidia_icd.json`
pointing at `libGLX_nvidia.so.0` — `vulkaninfo` instantiates the NVIDIA ICD and
enumerates the H100. `NVIDIA_DRIVER_CAPABILITIES` being unset therefore looks
benign, and the `Failed to CreateInstance in ICD 5` line is one of the five
non-NVIDIA ICDs (intel/radeon/virtio/lavapipe) failing on headless hardware —
normal noise, not the fault. The container sits on a vGPU layer
(`CUDA_DEVICE_MEMORY_SHARED_CACHE=/usr/local/vgpu/...`), which is the remaining
environmental variable for RTX rendering.

Ops checklist, in order of preference:

1. Host driver rollback to an Isaac Sim 5.1-supported branch (570/580 series);
   this is the primary suspect and needs host access.
2. Under the vGPU profile, confirm RTX/Vulkan rendering support (the H100 is
   enumerated but Kit's RTX renderer is what crashes); re-check
   `NVIDIA_DRIVER_CAPABILITIES` only when (re)creating the container — the
   current container already has the graphics libraries.
3. Brute-force retries around the upstream `rc=139` wrapper (~6% boot success
   observed here; each failed attempt costs ~2-4 min due to the dump hang).

When a GPU run finally succeeds, also verify camera intrinsics under the
resolution override: `run_program` defaults to 800x512 (non-4:3) while
RoboDojo's camera-type tables carry 4:3 apertures, and
`get_camera_intrinsics` derives `fy = fx` from the horizontal aperture. Check
`mask_to_point_cloud` / `localize_object` reprojection against a known object
center in `examples/robodojo/smoke_planner_arm.py` before trusting grasp
offsets.

## Footprint

`third_party/RoboDojo` 66GB · conda env 20GB · pip cache 2.4GB ≈ **88GB total**
(`/workspace` has 555GB free).

## Harness integration status (Phase 2 complete, 2026-12-08)

Public wiring is done; `cap-harness` now routes the `robodojo` benchmark end to
end (CPU-testable without Isaac Sim):

- `contracts.JOINT_DIMENSIONS["robodojo"] = 6`; the earlier test-time
  monkeypatches are removed.
- `registry`: `"robodojo."` embodiment prefix + `ROBODOJO_PUBLIC_TOOL_NAMES`
  (`robodojo.get_task_metadata`, `robodojo.get_controller_metadata`).
- `configs/environments.json`: `simulators.robodojo` declares
  `"conda_env": "RoboDojo"` (no `.venv-*`); `environments.simulator_spec` /
  `conda_environment_path` resolve it via `CONDA_PREFIX`/`CONDA_ENVS_PATH`/
  `CONDA_EXE`, and `configure_simulation_runtime_env("robodojo")` exports
  `OMNI_KIT_ACCEPT_EULA=YES`.
- `doctor`: `--runtime/--reset-embodiment robodojo`; checks
  `robodojo_package_imports` (distribution metadata only — importing isaacsim
  boots Kit), `robodojo_source` (checkout + four asset dirs + ASSET_VERSION),
  `robodojo_environment` (EULA exported), EGL exemption, conda-aware
  `resolved_environment_root`, and a reset probe with a 6-joint observation
  validator (`validate_observation_schema` assumes 7 joints).
- `run.py`: benchmark whitelist, `_CLOSE_AFTER_RECORDING`, `adapter.planner()`
  in-process cuRobo v2 wired as every motion provider, `default_camera="cam_head"`.
- `robodojo/planning.py`: one `CuroboPlanner` (from the benchmark checkout,
  `Assets/Robots/x5/curobo.yml`) serves both arms via per-call
  `real_robot_pose`; cuRobo interpolates at sim dt (4 ms) and results are
  resampled to the 25 Hz control period; IK / joint / pose / synchronized
  planning implemented; x5 `delta_matrix` is identity, so link6 poses pass
  straight through as tool poses.
- Adapter accepts `camera_width/camera_height/horizon/save_dir`; camera sizes
  override the RoboDojo camera-type tables, `horizon` truncates the task
  `step_lim`, and observation scratch never lands in the caller's cwd.
- `cap-harness run/doctor` hard-exit for robodojo after artifacts are finalized
  (Kit leaves non-daemon threads; a plain interpreter exit hangs).
- Tests: `tests/test_robodojo.py` (35: registry/codec/lifecycle/planning),
  `tests/test_robodojo_run.py` (run_program wiring incl. close-after-finalize),
  `tests/test_robodojo_smoke.py` (opt-in GPU smoke, script mode preferred).

Remaining:

- GPU end-to-end acceptance (smoke → `doctor --reset` → `cap-harness run`)
  waits on the machine-level Kit boot instability above.
- `cap-harness batch` worker pools share one process per generation; until Kit
  teardown is fixed, run RoboDojo seeds as separate `cap-harness run`
  invocations (each hard-exits cleanly) instead of batch workers.
- Optional: wire the iterative-debugging skill scripts (they currently know the
  `.venv-*` benchmark layout only).
