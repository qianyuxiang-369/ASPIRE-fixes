#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO_ROOT/scripts/lib/venv_backing.sh"
VENV_ROOT="${CAP_HARNESS_ROBOCASA_VENV:-$(resolve_canonical_venv "$REPO_ROOT" ".venv-robocasa")}"
UV_CACHE_ROOT="${CAP_HARNESS_ROBOCASA_CACHE:-$REPO_ROOT/.uv-cache}"
PYTHON_BIN="${CAP_HARNESS_PYTHON:-python3.11}"
SKIP_ASSETS=0

for arg in "$@"; do
  case "$arg" in
    --skip-assets)
      SKIP_ASSETS=1
      ;;
    *)
      printf 'usage: %s [--skip-assets]\n' "$0" >&2
      exit 2
      ;;
  esac
done

if [[ "$(basename -- "$VENV_ROOT")" != ".venv-robocasa" ]]; then
  printf 'error: RoboCasa365 environment basename must be exactly .venv-robocasa: %s\n' \
    "$VENV_ROOT" >&2
  exit 2
fi
command -v uv >/dev/null || { printf 'error: uv is required\n' >&2; exit 1; }

mkdir -p "$REPO_ROOT/third_party" "$(dirname -- "$VENV_ROOT")" "$UV_CACHE_ROOT"

if [[ ! -d "$REPO_ROOT/third_party/robosuite-upstream/.git" ]]; then
  git clone --depth 1 https://github.com/ARISE-Initiative/robosuite.git \
    "$REPO_ROOT/third_party/robosuite-upstream"
fi
if [[ ! -d "$REPO_ROOT/third_party/robocasa365/.git" ]]; then
  git clone --depth 1 --branch robocasa365_release \
    https://github.com/robocasa/robocasa.git \
    "$REPO_ROOT/third_party/robocasa365"
fi

uv venv --allow-existing --python "$PYTHON_BIN" "$VENV_ROOT"

# Run outside REPO_ROOT so [tool.uv].override-dependencies (mujoco==3.3.0, numpy==1.26.4)
# for LIBERO/Robosuite does not downgrade RoboCasa365's required mujoco==3.3.1 / numpy==2.2.5.
(
  cd /tmp
  UV_CACHE_DIR="$UV_CACHE_ROOT" uv pip install --python "$VENV_ROOT/bin/python" \
    -e "$REPO_ROOT/third_party/robosuite-upstream" \
    -e "$REPO_ROOT/third_party/robocasa365" \
    "imageio[ffmpeg]>=2.34" requests PyYAML pytest
  UV_CACHE_DIR="$UV_CACHE_ROOT" uv pip install --python "$VENV_ROOT/bin/python" --no-deps \
    "mujoco==3.3.1" "numpy==2.2.5" "scipy==1.15.3"
  UV_CACHE_DIR="$UV_CACHE_ROOT" uv pip install --python "$VENV_ROOT/bin/python" --no-deps \
    -e "$REPO_ROOT"
)

cp -n "$REPO_ROOT/third_party/robosuite-upstream/robosuite/macros.py" \
  "$REPO_ROOT/third_party/robosuite-upstream/robosuite/macros_private.py" || true
cp -n "$REPO_ROOT/third_party/robocasa365/robocasa/macros.py" \
  "$REPO_ROOT/third_party/robocasa365/robocasa/macros_private.py" || true

if [[ "$SKIP_ASSETS" -eq 0 ]]; then
  "$VENV_ROOT/bin/python" "$REPO_ROOT/scripts/download_robocasa_assets.py"
fi

"$VENV_ROOT/bin/python" - <<'PY'
import sys
from pathlib import Path
import cap_harness, mujoco, numpy, robocasa, robosuite

root = Path(sys.prefix).resolve()
assert root.name == ".venv-robocasa", root
assert mujoco.__version__ == "3.3.1", mujoco.__version__
assert numpy.__version__ == "2.2.5", numpy.__version__
print(
    f"Verified RoboCasa365 runtime: {root} robosuite={robosuite.__version__} "
    f"robocasa={robocasa.__version__} mujoco={mujoco.__version__}"
)
PY

