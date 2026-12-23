#!/usr/bin/env bash
# Run the vendor's depth fix in a disposable G1 simulation checkout.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
vendor="$root/third_party/机器人统一接口"
patch="$vendor/sdk/current/docs/g1-mujoco-depth.patch"
commit=8143eab5425ce36a2b389aabaa2b50624641e820
printf '%s  %s\n' c0a15ef27ee0c001557a7eeb5c4276e39b7a3ccf4fa6065967e5e2702006d8a5 "$patch" | sha256sum --check --status

build=$(mktemp -d /tmp/aspire-g1-mujoco.XXXXXXXX)
trap 'rm -rf -- "$build"' EXIT
git -C "$vendor/repos/pyrobotool_backend" archive "$commit" | tar -x -C "$build"
git -C "$build" apply "$patch"
env -i PATH=/usr/bin:/bin HOME="$HOME" PYTHONPATH="$build/src:$build/third_party" \
    NO_PROXY=127.0.0.1,localhost MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 \
    "$root/.venv-pyrobot-mujoco/bin/python" -B "$build/scripts/g1_mujoco.py"
