#!/usr/bin/env bash
# Install the committed SDK checkout without writing build files into it.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repos="$root/third_party/机器人统一接口/repos"
sdk="$repos/pyrobot-sdk"
all=false
if [[ ${1:-} == --all ]]; then
    all=true
    shift
fi
if [[ ! -e "$sdk/.git" ]]; then
    git clone https://github.com/pym-alt/pyrobot-sdk.git "$sdk"
fi
revision="$(git -C "$sdk" rev-parse --verify --end-of-options "${1:-200fcbd188db2baaca24d31ff50af95eda1274f1}^{commit}")"
backend=9359b6d2b297cd710770df74d530644b431cc712
rosbridge=301c88093b196697aef2152d8f1c8cd3ac494385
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
install_sdk() {
    uv --no-config pip install --python "$1" --reinstall-package pyrobot-sdk "git+file://$sdk@$revision" "${@:2}"
    uv --no-config pip check --python "$1"
}
install_sdk "$python"
if [[ $all == true ]]; then
    # Keep the upstream worktrees intact, including any local research branches.
    bundle="sim-${revision:0:12}-${backend:0:12}-${rosbridge:0:12}"
    if [[ ! -d "$UV_PROJECT_ENVIRONMENT/$bundle" ]]; then
        build=$(mktemp -d "$UV_PROJECT_ENVIRONMENT/sim.XXXXXXXX")
        trap 'rm -rf -- "$build"' EXIT
        git -C "$sdk" archive --prefix=pyrobot-sdk/ "$revision" | tar -xf - -C "$build"
        git -C "$repos/pyrobotool_backend" archive --prefix=pyrobotool_backend/ "$backend" | tar -xf - -C "$build"
        echo "$backend" > "$build/pyrobotool_backend/REVISION"
        # Only the solver and its Python transport dependency are used here.
        git -C "$repos/rosbridge" archive --prefix=rosbridge/ "$rosbridge" \
            kinematic_solver robo_rosbridge | tar -xf - -C "$build"
        echo "$rosbridge" > "$build/rosbridge/REVISION"
        mv -T "$build" "$UV_PROJECT_ENVIRONMENT/$bundle"
    fi
    install_sim_env() {
        local env="$root/.venv-pyrobot-$1"
        if [[ ! -x "$env/bin/python" ]]; then
            uv --no-config venv --python 3.11 "$env"
        fi
        install_sdk "$env/bin/python" -r "$UV_PROJECT_ENVIRONMENT/$bundle/pyrobotool_backend/pyproject.toml" \
            --extra dev --extra aruco scipy "${@:2}"
    }
    install_sim_env backend numpy==1.26.4 opencv-python-headless==4.11.0.86
    install_sim_env mujoco mujoco==4.2.0
    ln -sfnT "$bundle" "$UV_PROJECT_ENVIRONMENT/repos"
fi
"$python" -m cap_harness.pyrobot.server --help >/dev/null
echo "PyRobot ready: $python"
