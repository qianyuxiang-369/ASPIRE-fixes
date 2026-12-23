#!/usr/bin/env bash
# Bootstrap the dedicated PyRobot development environment, including the local SDK.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
wheel="${1:-$root/third_party/机器人统一接口/sdk/current/pyrobot_sdk-0.1.0-py3-none-any.whl}"
wheel="$(realpath "$wheel")"
printf '%s  %s\n' 'ebe98355bff071f28f6209fb71a5c23833cd1b4095965cfd4b34aef8a21d400d' "$wheel" | sha256sum -c -
cd "$root"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export UV_PROJECT_ENVIRONMENT="$root/.venv-pyrobot"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$root/.uv-cache}"
export UV_LINK_MODE=copy
if [[ -L "$UV_PROJECT_ENVIRONMENT" ]]; then
    echo "Refusing to install into a symlinked .venv-pyrobot" >&2
    exit 1
fi
uv sync --frozen --python 3.10 --extra agent --extra dev --inexact
python="$UV_PROJECT_ENVIRONMENT/bin/python"
uv pip install --python "$python" --reinstall-package pyrobot-sdk "$wheel"
uv pip check --python "$python"
"$python" -m cap_harness.pyrobot.server --help >/dev/null
echo "PyRobot ready: $python"
