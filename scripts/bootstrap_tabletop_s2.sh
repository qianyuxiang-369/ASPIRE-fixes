#!/usr/bin/env bash
# Bootstrap the S2 tabletop benchmark environment (.venv-tabletop).
#
# The simulator checkout is private; this script clones it with `gh` when missing and
# installs the pinned runtime + mink + the harness into the checkout-local venv.
# Dependencies are installed from /tmp because the Fenglong_EdenSim root pyproject pins
# numpy==2.3.5 (Genesis stack) while tabletop_s2 requires numpy==2.5.5 / mujoco==3.16.0.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CLONE="${CAP_HARNESS_TABLETOP_S2_ROOT:-$REPO_ROOT/third_party/Fenglong_EdenSim}"
VENV="${CAP_HARNESS_TABLETOP_S2_VENV:-$CLONE/.venv-tabletop}"
PYTHON_BIN="${CAP_HARNESS_PYTHON:-python3.12}"
BRANCH="${CAP_HARNESS_TABLETOP_S2_BRANCH:-codex/s2-tabletop-sim-assets}"
# Pinned upstream commit (scene_v7 benchmark assets); verified against SHA256SUMS below.
PINNED_SHA=1be936f11fb360b43f782a42ac27fdb87c2aa2e9

command -v uv >/dev/null || { printf 'error: uv is required\n' >&2; exit 1; }

if [[ ! -e "$CLONE/.git" ]]; then
  command -v gh >/dev/null || {
    printf 'error: %s is missing and gh is required to clone the private simulator checkout\n' "$CLONE" >&2
    exit 1
  }
  mkdir -p "$(dirname -- "$CLONE")"
  gh repo clone Pyromind-Dynamics/Fenglong_EdenSim "$CLONE" -- --branch "$BRANCH"
fi

if [[ -n "$(git -C "$CLONE" status --porcelain --untracked-files=all)" ]]; then
  printf 'error: upstream working tree is dirty\n' >&2
  exit 1
fi

# Lock the checkout to the pinned commit: the harness mount points (suites, scene,
# evaluators) are calibrated against this exact tree.
git -C "$CLONE" cat-file -e "$PINNED_SHA^{commit}" || git -C "$CLONE" fetch --all --quiet
git -C "$CLONE" checkout --quiet --detach "$PINNED_SHA"
if [[ "$(git -C "$CLONE" rev-parse HEAD)" != "$PINNED_SHA" ]]; then
  printf 'error: %s is not at the pinned commit %s\n' "$CLONE" "$PINNED_SHA" >&2
  exit 1
fi

if [[ ! -f "$CLONE/tabletop_s2/scene/station.xml" ]]; then
  printf 'error: %s does not look like the Fenglong_EdenSim checkout (tabletop_s2/scene/station.xml missing)\n' "$CLONE" >&2
  exit 1
fi

uv venv --allow-existing --python "$PYTHON_BIN" "$VENV"

(
  cd /tmp
  uv pip install --python "$VENV/bin/python" -r "$CLONE/tabletop_s2/requirements.txt"
  uv pip install --python "$VENV/bin/python" "mink>=0.0.4"
  uv pip install --python "$VENV/bin/python" "imageio[ffmpeg]>=2.34" requests PyYAML pytest
  uv pip install --python "$VENV/bin/python" --no-deps -e "$REPO_ROOT"
)

(
  cd "$CLONE/tabletop_s2"
  sha256sum -c SHA256SUMS >/dev/null
)

printf 'tabletop_s2 environment ready: %s\n' "$VENV"
printf 'verify: MUJOCO_GL=egl %s -c "import mujoco, mink, cap_harness.tabletop_s2; print(mujoco.__version__)"\n' "$VENV/bin/python"
printf 'gate:   MUJOCO_GL=egl %s examples/tabletop_s2/scripted_gate.py --case 0 --replicate 0\n' "$VENV/bin/python"
