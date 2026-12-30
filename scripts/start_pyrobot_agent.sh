#!/usr/bin/env bash
# Attach a fresh coding agent to an existing local PyRobot MCP server.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unset PYTHONPATH PYTHONHOME
export VIRTUAL_ENV="$root/.venv-pyrobot"
export UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV"
export PATH="$VIRTUAL_ENV/bin:$PATH"
if [[ ! -x "$VIRTUAL_ENV/bin/python" ]]; then
    echo "Run scripts/install_pyrobot_sdk.sh first." >&2
    exit 1
fi
port="${ASPIRE_PYROBOT_PORT:-8223}"
[[ "$port" =~ ^[0-9]+$ ]] || { echo "Invalid ASPIRE_PYROBOT_PORT" >&2; exit 1; }
"$VIRTUAL_ENV/bin/python" - "$port" <<'PY'
import json
import sys
import urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=5) as response:
    health = json.load(response)
if health.get("session_status", {}).get("state") == "invalid":
    raise SystemExit("PyRobot session invalid. Check the backend before restarting the service.")
if not health.get("ok") or health.get("backend") != "pyrobot":
    raise SystemExit("Start the PyRobot MCP server first.")
print("PyRobot MCP", health)
PY
mode=()
tool_guide=""
ASPIRE_PYROBOT_PROVIDER="${ASPIRE_PYROBOT_PROVIDER:-codex}"
if [[ "$ASPIRE_PYROBOT_PROVIDER" == codex || "$ASPIRE_PYROBOT_PROVIDER" == sub2api ]]; then
    provider=(-m "${ASPIRE_PYROBOT_MODEL:-gpt-6-luna}" -c 'model_reasoning_effort="high"')
    if [[ "$ASPIRE_PYROBOT_PROVIDER" == sub2api ]]; then
        PYROBOT_MODEL_KEY="$(cat "$HOME/.config/aspire/pyrobot-sub2api.key")"
        export PYROBOT_MODEL_KEY
        provider+=(-c 'model_provider="sub2api"'
            -c 'model_providers.sub2api={name="Sub2API",base_url="https://sub2api.xsclymj.com/v1",env_key="PYROBOT_MODEL_KEY",wire_api="responses"}')
    else
        provider+=(-c 'model_provider="openai"')
    fi
    tool_guide=$(cat <<'GUIDE'
使用 functions.exec 调用 MCP 时，以下是 JavaScript 工具层的操作，不要写进 Python 策略。
采图或主动观测返回 r 后，在同一单元先 store 完整结果（逐帧换键，保留到比较结束），再分别输出结果和图像。禁止 text(r) 或打印 Base64。
const v = r.structuredContent ?? JSON.parse(r.content[0].text);
store("frame", v);
text(v);
for (const b of r.content.slice(1)) {
  if (b.type === "image") image(b);
  if (b.type === "text") text(b.text);
}
JPEG 与原图同尺寸，显示可能缩放。按标注的原图宽高选点，任务允许时用同帧 rgb[v,u] 核对，再取 depth[v,u]。若指定仅用深度则不要加载 RGB。不要用 cap_read_array 获取预览或重拍。
跨策略从实际返回结构提取引用，不手抄引用或标定数值。例如第一段直接返回 capture 的 SDK Result 时，确认成功后拼接下一段 Python 源码：
const ref = load("frame").result.data.rgb.ref;
const prefix = "obs = load_observation(" + JSON.stringify(ref) + ")\n";
在 Python 中直接用 obs.depth、obs.intrinsics 和 obs.camera_pose。若明确要求只加载单个数组，则用 load_array 和对应数组的 ref，所需数值由 JS 从同帧结果提取。
GUIDE
)
elif [[ "$ASPIRE_PYROBOT_PROVIDER" == pyromind ]]; then
    gateway="https://token-plan-cn-east-1.pyromind-asia.cn/v1"
    base_url="${LLM_BASE_URL:-$gateway}"
    # Pair credentials with their configured destination. Never send an unrelated
    # global OpenAI key to the default gateway or source a shell file.
    if [[ -n "${LLM_BASE_URL:-}" && -n "${OPENAI_API_KEY:-}" ]]; then
        PYROBOT_MODEL_KEY="$OPENAI_API_KEY"
    else
        PYROBOT_MODEL_KEY="$("$VIRTUAL_ENV/bin/python" -I - "$root/.env.llm" "${base_url%/}" <<'PY'
import sys
from dotenv import dotenv_values

config = dotenv_values(sys.argv[1])
if (config.get("LLM_BASE_URL") or "").rstrip("/") == sys.argv[2]:
    print(config.get("OPENAI_API_KEY") or "")
PY
)"
    fi
    : "${PYROBOT_MODEL_KEY:?Set LLM_BASE_URL and OPENAI_API_KEY for the PyRobot model gateway}"
    export PYROBOT_MODEL_KEY
    provider=(-m deepseek/deepseek-flash
        -c 'model_provider="pyromind"'
        -c "model_providers.pyromind={name=\"Pyromind\",base_url=\"${base_url%/}\",env_key=\"PYROBOT_MODEL_KEY\",wire_api=\"responses\"}"
        -c 'model_reasoning_effort="low"')
else
    echo "ASPIRE_PYROBOT_PROVIDER must be sub2api, pyromind or codex" >&2
    exit 1
fi
if [[ "${1:-}" == "exec" ]]; then
    mode=(exec)
    shift
    if [[ "${1:-}" == "--approve-program" ]]; then
        mode+=(--ephemeral --sandbox read-only
            -c 'mcp_servers.cap.tools.get_capability_graph.approval_mode="approve"'
            -c 'mcp_servers.cap.tools.cap_run_program.approval_mode="approve"')
        shift
        if [[ "${1:-}" == "--approve-stop" ]]; then
            mode+=(-c 'mcp_servers.cap.tools.cap_sdk__stop.approval_mode="approve"')
            shift
        fi
    fi
fi
task="${*:-读取一侧手臂的状态和一帧可用的 RGB 图像，报告采样时间、末端位姿和深度有效比例。}"
exec codex "${mode[@]}" "${provider[@]}" -C "$root" \
    -c "mcp_servers.cap.url=\"http://127.0.0.1:$port/mcp/\"" \
    -c 'mcp_servers.cap.http_headers={"X-ASPIRE-Image-Mode"="content"}' \
    -c 'mcp_servers.cap.enabled=true' \
    -c 'mcp_servers.cap.required=true' \
    -c 'mcp_servers.cap.tool_timeout_sec=240' \
    "这是 PyRobot SDK MCP 会话。遵循 AGENTS.md，启动只观察。只执行授权任务，不在 shell 里控制机器人。先调用 MCP 工具 get_capability_graph。其 capabilities 给出 g1_mujoco 与运动权限，设备的 get_capabilities() 不含这些字段。能力图为缓存，session_status 只反映最近业务调用，invalid 时停止并报告。
按 sdk_policy 的方法签名、构造器、字段类型和语法写分段 Python，交给 cap_run_program(code=...)。只用列出的函数，数组支持 .T 和数值或布尔 .astype(dtype)，禁止其他方法、下标写入和推导式。每条路径须为 result 赋值，可先设默认值，严格遵守任务指定的分段、结果字段及类型。策略内直接用原始数组，跨策略先返回完整观测，再用 load_observation(ref) 传入该帧 RGB 的引用字符串，直接获得同一帧的 Observation。禁止抄写内外参。
在代码中逐次检查 Result.success。可空字段缺失时原样保留 None，继续独立观测。在依赖动作或复位前记录实测值并与目标比较，缺少证据就报告未验证，复位单独验收。失败保留 error，本段不能再发运动。先检查 calls、result、motion_locked 和实际状态，再决定能否另起策略恢复。禁止盲目回退、重发已成功或状态未知的运动。空闲停止用 pyrobot.stop()，独立中断用 cap_sdk__stop。
观测范围不足时考虑其他可用视角。capture 不移动，observe_area 只用于支持主动观测的相机，会移动手臂，使用该相机的 camera_pose。扫描可能移动头腰，成功后才读本次场景。预览只供参考，preview_error 仅代表预览生成失败。缺深度时有效率为 None，缺深度、内参或相机位姿时不推算基座坐标。定位须核实目标整体与所选点的关系，区分表面和中心。
单位为 base_link、米、弧度、秒、XYZW。按程度描述的整手手势用 set_gripper，按 get_state 实测开度验收（S2 米，S6 opening_ratio 从 0 闭到 1 开）。仅在指定单指姿态时用 set_skillhand，不自行用弯曲角代替开度。运动无额外限幅或到位验证。判断某侧不变时计算并返回该侧前后差值。报告未达标项和关键失败。

$tool_guide
任务
$task"
