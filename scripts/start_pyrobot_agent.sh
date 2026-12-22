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
采图调用返回 r 后，在同一单元把结果和每张图分别输出，禁止 text(r) 或打印 Base64：
const v = r.structuredContent ?? JSON.parse(r.content[0].text);
store("frame", v);
text(v);
for (const b of r.content.slice(1)) {
  if (b.type === "image") image(b);
  if (b.type === "text") text(b.text);
}
先查看输出的图像再选像素。不要用 cap_read_array 获取预览，也不要为了看图重拍。
跨策略引用必须从 load("frame") 的实际返回结构提取，不要手抄 ref。例如第一段直接返回 capture 的 Result 时，检查成功且深度存在后，用以下方式拼接下一段 Python 源码：
const ref = load("frame").result.data.depth.ref;
const prefix = "depth = load_array(" + JSON.stringify(ref) + ")\n";
将 prefix 与自主生成的后续代码拼接后一次提交。多帧用不同存储键，使用对应帧的内外参。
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
    fi
fi
task="${*:-读取一侧手臂的状态和一帧可用的 RGB 图像，报告采样时间、末端位姿和深度有效比例。}"
exec codex "${mode[@]}" "${provider[@]}" -C "$root" \
    -c "mcp_servers.cap.url=\"http://127.0.0.1:$port/mcp/\"" \
    -c 'mcp_servers.cap.http_headers={"X-ASPIRE-Image-Mode"="content"}' \
    -c 'mcp_servers.cap.enabled=true' \
    -c 'mcp_servers.cap.required=true' \
    -c 'mcp_servers.cap.tool_timeout_sec=240' \
    "这是 PyRobot SDK MCP 会话。启动仅观察，不做额外运动。遵循 AGENTS.md，先通过原生 MCP 工具 get_capability_graph 发现本次会话开放的 SDK 接口、数据结构和策略语法。能力图是缓存快照，session_status 只反映最近的 SDK 业务调用，invalid 时停止任务并报告。优先根据 sdk_policy.methods、record_types 和 constructors 编写 Python 策略，提交给 cap_run_program(code=...)。遵守 sdk_policy.syntax，禁止 .append()、下标写入和数组方法。末尾顶格写 result = ...，也可以在末尾 if/else 的每个分支都以 result 赋值结束。result 严格遵循任务指定的类型和结构。以 pyrobot 调用 SDK，逐次检查 Result.success，失败保留 error 并停止依赖该结果的操作。成功后也要按 record_types 检查可空字段，缺少深度时有效率为 None，缺少深度、内参或相机位姿时不要推算基座坐标。本段策略直接对原始 RGB-D、点云数组计算，没有 .ref 属性；跨策略复用上一段返回的数组时使用 load_array(ref)。预览图只供参考。检查返回的 ok、calls、result、motion_locked 和图像。所有单位与坐标系与原版 SDK 一致：base_link、米、弧度、秒、XYZW 四元数、米制夹爪开度。扫描会移动头部和腰部，确认成功后才能读取本次场景。运动无额外客户端限幅或到位验证，后续动作前先核实反馈。中止正在执行的程序时用独立 cap_sdk__stop。不要在 shell 里运行机器人代码。详见 docs/pyrobot.md。只执行用户明确请求的操作。运动状态未知时禁止重发。

$tool_guide
任务
$task"
