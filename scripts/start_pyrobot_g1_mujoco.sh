#!/usr/bin/env bash
# Run the same unmodified Backend snapshot as the PyRobot benchmark.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build="${PYROBOT_REPOS:-$root/.venv-pyrobot/repos}/pyrobotool_backend"
if [[ -f "$build/REVISION" ]]; then
    commit=$(<"$build/REVISION")
else
    commit=$(git -C "$build" rev-parse HEAD)
fi
case "${G1_SCENE:-}" in
    ""|flat60) ;;
    *) echo "Unsupported G1_SCENE (use flat60 or leave unset)" >&2; exit 1 ;;
esac

entry="$build/scripts/g1_mujoco.py"
if (( $# )); then
    entry="$root/scripts/pyrobot_g1_video.py"
fi
# Isolate the child from terminal Ctrl+C. Forward one signal and wait for
# offline rendering to finish.
env -i PATH=/usr/bin:/bin HOME="$HOME" PYTHONPATH="$build:$build/src:$build/third_party" \
    NO_PROXY=127.0.0.1,localhost MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 G1_SCENE="${G1_SCENE:-}" \
    G1_REVISION="$commit" setsid "$root/.venv-pyrobot-mujoco/bin/python" -B "$entry" "$@" &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true' TERM INT
wait "$pid" || {
    rc=$?
    kill -0 "$pid" 2>/dev/null || exit "$rc"
    wait "$pid"
}
