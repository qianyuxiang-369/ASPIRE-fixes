## PyRobot simulation profile

Use this profile for the API, execution settings and evidence throughout the shared Fix Loop and EvoSearch protocols. It takes precedence over the tabletop examples, service probes and program rules for other benchmarks.

- Use only `.venv-pyrobot/bin/cap-harness` with `--benchmark pyrobot-sim --init-mode saved`. The harness starts its own local simulator, solver and SDK. Use the benchmark's default horizon and calibrated camera sizes. Keep video recording enabled. Use the assigned campaign seeds. Reserve the held-out set until the program is frozen.
- Stage 0 uses `.claude/skills/iterative-debugging/scripts/pyrobot_snapshot.py` on the first development seed. Inspect the RGB keyframes and SDK observations in `source/program-result.json`. Array references correspond to the saved arrays under `pyrobot/run/*/arrays`. Keep each submitted policy self-contained.
- Use only the public `pyrobot` SDK methods advertised in that snapshot. Use only public API metadata. The SDK policy runtime injects the constructors, builtins and approved NumPy functions. Their exact signatures and names are available from `cap_harness.pyrobot.native` (description, RECORD_TYPES, CONSTRUCTORS) and `cap_harness.pyrobot.sdk_policy` (NUMPY, NUMPY_LINALG, BUILTINS) in the client interpreter. Imports are disabled inside a policy. Only assign to variables. Assign `result` on every path. A top-level default is sufficient. Arrays support `.T` and numeric or boolean `.astype(dtype, *, copy=True)`. The batch runner checks standalone syntax and signatures before starting workers.
- Derive scene geometry from public observations at runtime. Use only the operator's goal and explicitly supplied robot calibration as external measurements. Keep simulator assets, internal state, evaluation code, seed identities and host-only fields out of policy design. This includes `simulation.condition`, raw simulation trajectories and station ground truth. Never use an external device URL.
- Diagnose development trials with `outcome.json`, `source/program-result.json`, `trace/calls/*/output.json`, RGB keyframes and `media/videos/overview.mp4`. Use `evaluation/protocol.json` for terminal checks and errors. Scores are evidence for the next iteration, never inputs to a running policy. Treat missing artifacts and harness errors as incomplete runs.

For Fix Loop assignments set CAP_HARNESS=.venv-pyrobot/bin/cap-harness, INIT_MODE=saved,
MUJOCO_EGL_DEVICE_ID=$GPU and CUDA_VISIBLE_DEVICES=$GPU. Work from the repository root.
Use the supplied shared excerpts, the PyRobot library entry (skills/pyrobot.md)
and public SDK signatures. Never read examples, prior solutions or other tasks. Use cap-harness run
for Stage 0 with the assigned benchmark, suite, task ID, seed, saved init, --flat-run-dir and
--output-root under your own debug/explore. Do not edit the snapshot. Keep all videos.
Additional exploration probes must be observation-only. Every motion program counts as a
numbered version and runs on the complete development set. The policy syntax whitelist
is SYNTAX in sdk_policy. Check it and the range-only loop rule before the first submission.
Count v00 toward the eight-version total and toward the three versions for its failure
mode. MAX_STEPS is the per-episode horizon. Report development sweeps and probes separately.
