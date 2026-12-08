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

### GPU e2e status: BLOCKED — this host's H100 is not a supported GPU (2026-12-08)

Root cause confirmed against the official Isaac Sim 5.1 requirements
(`docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html`):
**"GPUs without RT Cores (A100, H100) are not supported."** This host's H100
has no RT cores, so RoboDojo's Isaac Sim renderer cannot run here; the Kit
boot segfaults are the symptom, not a driver defect. Evidence fits: Vulkan
enumerates the H100 (H100 still supports Vulkan rasterization), but the RTX
pipeline cannot initialize; the single "successful" boot (1 of ~19 attempts)
rode a 63-frame `_wait_for_viewport` timeout to Startup Complete — no rendered
frames even then. A driver rollback (595 → 570/580) will not add RT cores and
is not expected to help. `robocasa365` is unaffected because MuJoCo renders
through OpenGL/EGL rasterization, not RTX.

Unblock: run on an **RTX-class GPU with ≥16 GB VRAM** (GeForce RTX 4080/5080,
L40/L40S, RTX A6000, RTX PRO 6000, …). The harness already ships `l40`,
`rtx5090`, and `a6000` profiles, so no code changes are needed — only an RTX
host; then run the acceptance commands above.

Earlier diagnosis kept for reference: `libGLU.so.1` was genuinely missing and
is fixed; the NVIDIA graphics stack in this container is fully mounted
(`/usr/lib64/libnvidia-glcore*.595.91.07`, `libnvidia-eglcore`,
`/etc/vulkan/icd.d/nvidia_icd.json` → `libGLX_nvidia.so.0`, H100 enumerated by
Vulkan); `NVIDIA_DRIVER_CAPABILITIES` being unset is benign; `vulkaninfo`'s
"ICD 5" failures are non-NVIDIA ICD probe noise. Additional ruled-out causes:
pytest, adapter/config code, camera/video/kit flags, multiGPU, stack ulimit,
`user.config.json`, Kit caches, leftover GPU orphans, iray/MDL extensions.
Upstream `scripts/eval_policy.sh` retries `rc=139` up to 10 times — boot
fragility is expected upstream, but not usable as a workaround on unsupported
hardware.

When an RTX host is available, also verify camera intrinsics under the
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
  waits on an RTX-class GPU host; this server's H100 is explicitly unsupported
  by Isaac Sim 5.1 (no RT cores — see above), so no driver or container change
  will unblock it here.
- `cap-harness batch` worker pools share one process per generation; until Kit
  teardown is fixed, run RoboDojo seeds as separate `cap-harness run`
  invocations (each hard-exits cleanly) instead of batch workers.
- Optional: wire the iterative-debugging skill scripts (they currently know the
  `.venv-*` benchmark layout only).
