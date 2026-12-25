#!/usr/bin/env bash
# Install the committed SDK checkout without writing build files into it.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
sdk="$root/third_party/机器人统一接口/repos/pyrobot-sdk"
if [[ ! -e "$sdk/.git" ]]; then
    git clone https://github.com/pym-alt/pyrobot-sdk.git "$sdk"
fi
revision="$(git -C "$sdk" rev-parse --verify --end-of-options "${1:-f730b8d53013f00b33576cebfba5b56346b20e52}^{commit}")"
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
uv pip install --python "$python" --reinstall-package pyrobot-sdk "git+file://$sdk@$revision"
uv pip check --python "$python"
"$python" -m cap_harness.pyrobot.server --help >/dev/null
echo "PyRobot ready: $python"
