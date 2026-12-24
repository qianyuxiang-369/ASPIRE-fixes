#!/usr/bin/env bash
# Run the pinned vendor simulation from a disposable checkout.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
vendor="$root/third_party/机器人统一接口"
commit=463e112bf2c0523a42a8a55433f34a58e27100ce
case "${G1_SCENE:-}" in
    ""|flat60) ;;
    *) echo "Unsupported G1_SCENE (use flat60 or leave unset)" >&2; exit 1 ;;
esac

build=$(mktemp -d /tmp/aspire-g1-mujoco.XXXXXXXX)
trap 'rm -rf -- "$build"' EXIT
git -C "$vendor/repos/pyrobotool_backend" archive "$commit" | tar -x -C "$build"
env -i PATH=/usr/bin:/bin HOME="$HOME" PYTHONPATH="$build/src:$build/third_party" \
    NO_PROXY=127.0.0.1,localhost MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 G1_SCENE="${G1_SCENE:-}" \
    "$root/.venv-pyrobot-mujoco/bin/python" -B "$build/scripts/g1_mujoco.py"
