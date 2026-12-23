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
if [[ "${ASPIRE_PYROBOT_PROVIDER:-codex}" == codex ]]; then
    provider=(-m gpt-6-luna -c 'model_provider="openai"' -c 'model_reasoning_effort="high"')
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
先观察预览再选点。预览缩放时按原图尺寸换算像素，任务允许时用同帧原始 RGB 核对。若指定仅用深度则不要加载 RGB。不要用 cap_read_array 获取预览或重拍。
跨策略引用必须从 load("frame") 的实际返回结构提取，不要手抄 ref。例如第一段直接返回 capture 的 Result 时，检查成功且深度存在后，用以下方式拼接下一段 Python 源码：
const ref = load("frame").result.data.depth.ref;
const prefix = "depth = load_array(" + JSON.stringify(ref) + ")\n";
只拼接需要的数值和引用，整段 JSON 的 true/false/null 不是 Python 字面量。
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
    echo "ASPIRE_PYROBOT_PROVIDER must be pyromind or codex" >&2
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
    "这是 PyRobot SDK MCP 会话。启动仅观察，不做额外运动。遵循 AGENTS.md，先通过原生 MCP 工具 get_capability_graph 发现本次会话开放的 SDK 接口、数据结构和策略语法。g1_mujoco 和运动权限属于能力图 capabilities，不能从 SDK get_capabilities() 结果读取。能力图是缓存快照，session_status 只反映最近的 SDK 业务调用，invalid 时停止任务并报告。优先根据 sdk_policy.methods、record_types 和 constructors 编写 Python 策略，提交给 cap_run_program(code=...)。遵守 sdk_policy.syntax，禁止 .append()、下标写入和数组方法。复杂任务分段执行，用变量收集读数，末尾顶格写一次 result = ...。result 严格遵循任务指定的类型和结构。以 pyrobot 调用 SDK，逐次检查 Result.success，失败保留 error 并停止依赖该结果的操作。成功后也要按 record_types 检查可空字段，缺少深度时有效率为 None，缺少深度、内参或相机位姿时不要推算基座坐标。本段策略直接对原始 RGB-D、点云数组计算，没有 .ref 属性；跨策略复用时先在 result 返回完整观测，再用 load_array(ref) 计算。预览图只供参考，preview_error 仅表示对应 JPEG 生成失败。预检不能排除运行时错误。外层 ok=false 时先核对 calls、result 和 motion_locked，已成功的动作不要重发。所有单位与坐标系与原版 SDK 一致：base_link、米、弧度、秒、XYZW 四元数、S2 夹爪用米，S6 用 opening_ratio（0 闭合至 1 张开）。capture 读取当前视角，observe_area 会移动手臂，调整视角时用同一相机实拍的 camera_pose，不能用末端 ee_pose 代替。扫描可能移动头部和腰部，确认成功后才能读取本次场景。运动无额外客户端限幅或到位验证，后续动作前先核实反馈。判断某侧是否保持不变时，在策略中计算并返回该侧动作前后的差值，不能用左右两侧的差异代替。空闲停止验收用策略内 pyrobot.stop()；中断在途程序或明确要求独立停止时用 cap_sdk__stop。不要在 shell 里运行机器人代码。详见 docs/pyrobot.md。只执行用户明确请求的操作。运动状态未知时禁止重发。

$tool_guide
任务
$task"
