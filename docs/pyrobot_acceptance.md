# ASPIRE × PyRobot S2 运行与分阶段验收

在运行 ASPIRE 的开发机上开两个 Bash 终端。A 持有唯一的 SDK 会话，B 运行真实 Codex Agent。用已有 Mac 隧道时保持隧道在线。以下假定隧道在 **ASPIRE 开发机** 上提供 `http://127.0.0.1:18090`。只在 Mac 上监听的端口，不能通过另一台机器的 127.0.0.1 访问。若现场地址不同，只修改 A 的 `PYROBOT_URL`，省略 `/api/v1`。

```text
终端 B  中文任务 → Codex → get_capability_graph → 生成 Python 策略
                              ↓ cap_run_program(code=...)
终端 A  127.0.0.1:8223/mcp/ → ASPIRE PyRobot → 原版 SDK → 后端根地址
                              ↑ Result、图像预览、原始数组引用
终端 B  Agent 解释反馈                    终端 A  保存策略和会话日志
```

| 阶段 | 输入 | 通过证据 |
|---|---|---|
| 1 连接与释放 | 后端地址、S2 机型 | 只读服务就绪、能力快照、退出后能重新建连 |
| 2 自主生成代码 | 一条中文只读任务 | 生成的策略、实际读取调用、对应的测量结果 |
| 3 传感器和数据复用 | 两段策略、一次采图 | 双侧读数、RGB-D 原始数组、第二段复用、独立复算一致 |
| 3B 视觉定位 | 一帧头部 RGB-D、由 Agent 自选目标 | 目标表面像素、局部深度统计、同帧标定和基座坐标可复算 |
| 4 夹爪 | 现场确认的一侧、开度、时长、容差 | 一次指令和动作前后实测开度 |
| 5 单臂、双臂、扫描、条件分支 | 逐项确认的参数 | 各阶段实测误差、点云与分支调用次数 |

**第一次建议只做 1–3。** 4–5 需要单独重启运动服务并现场监督。文中数值示例不代表本机测量值。

## 0　前置检查与可选离线演练

新机器先按[安装说明](pyrobot.md#首次安装)准备 SDK 和独立环境。两个终端都在 ASPIRE 仓库根目录执行以下命令。

```bash
source .venv-pyrobot/bin/activate
export UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV"
export ASPIRE_PYROBOT_PORT=8223
```

终端 B 检查 SDK 和 Codex CLI 登录状态。确认现场图像允许发送给所选模型提供方。可选模型配置见[只读验收](pyrobot.md#只读验收)。

```bash
.venv-pyrobot/bin/python -I -c 'import sys, pyrobot_sdk, importlib.metadata as m; print(sys.executable, m.version("pyrobot-sdk"))'
codex --version
codex login status
```

预期 Python 路径含 `.venv-pyrobot`，SDK 版本为 `0.1.0`。PyRobot 默认使用 `gpt-6-luna`，可在下面的模拟测试日志 `agent.log` 中核实 `model` 和 `provider`。

可选离线演练只需终端 B。第一条运行模拟后端回归，第二条会请求真实模型并消耗额度，自己启动临时模拟服务。无需开真机隧道或启动终端 A。

```bash
.venv-pyrobot/bin/python -I -m pytest -q tests/test_pyrobot.py
.venv-pyrobot/bin/python -I -m pytest -q -s tests/pyrobot_agent_e2e.py -k 'test_sense or test_visual_localization'
```

第一条应全部通过。第二条预期 2 个用例通过，在 `outputs/pyrobot-agent/` 生成 `sense-*/` 和 `vision-*/`。感知用例的有效深度比例为 75%、中位数为 1 m、复用深度图算出的均值为 1.25 m。视觉用例要求模型从 MCP 预览识别红色圆形，第二段策略只复用同帧深度，计算值须与模拟场景一致。真机数值随现场变化。

## 1　真机只读连接、能力发现与会话释放

先确认后端已启动，Workbench 及其他控制客户端已释放 S2。即使只读，终端 A 也会占用独占会话。不要另外启动第二个 SDK 客户端。

### 终端 A

```bash
export PYROBOT_URL='http://127.0.0.1:18090'
.venv-pyrobot/bin/python -I -m cap_harness.pyrobot.server \
  --backend-url "$PYROBOT_URL" \
  --expected-model ubt_cruzr_s2 \
  --port "$ASPIRE_PYROBOT_PORT" \
  --log-dir "$PWD/outputs/pyrobot-runs/s2-readonly"
```

等待出现 `Application startup complete` 和监听地址。服务会建立会话、获取能力并维持心跳，不执行 Home、扫描或夹爪动作。无法启动时先检查隧道转发方向、后端地址、占用和机型。不要用去掉机型检查来掩盖连接错误。

### 终端 B

```bash
export HEALTH_URL="http://127.0.0.1:$ASPIRE_PYROBOT_PORT/health"
curl --noproxy '*' -fsS "$HEALTH_URL" | .venv-pyrobot/bin/python -m json.tool
RUN="$(curl --noproxy '*' -fsS "$HEALTH_URL" | .venv-pyrobot/bin/python -c 'import json,sys; h=json.load(sys.stdin); assert h["ok"] and h["backend"]=="pyrobot" and h["robot_model"]=="ubt_cruzr_s2" and h["motion_enabled"] is False and h["motion_locked"] is False and h["log_dir"]; print(h["log_dir"])')"
printf '本次日志目录 %s\n' "$RUN"
cat "$RUN/session.json"
```

若命令报错、RUN 为空或任何字段不符，先停下排查。预期健康响应示意如下。

```json
{
  "ok": true,
  "service_ok": true,
  "session_status": {"state": "last_success", "observed_at_utc": "2026-12-21T09:10:36+00:00"},
  "backend": "pyrobot",
  "robot_model": "ubt_cruzr_s2",
  "sdk_version": "0.1.0",
  "g1_mujoco": false,
  "motion_enabled": false,
  "motion_locked": false,
  "log_dir": "/path/to/ASPIRE/outputs/pyrobot-runs/s2-readonly/时间戳_001"
}
```

核对 `session.json` 中 `allow_motion=false`、`capabilities.sdk_version`、`capabilities.g1_mujoco=false`、`capabilities.arms`、`cameras`、`supported_apis`、`gripper_limits`。后端可以列出运动接口，本地只读服务仍会屏蔽发起新运动的接口。若开放了 stop，停止接口依然可用。健康页展示本地服务状态和上次业务调用的观测时间，后续实际读取才能证明设备当前可用。若 `session_status.state` 为 `invalid`，先核实后台会话与设备状态。心跳追踪见[会话诊断](pyrobot.md#会话诊断)。

**验证释放**　在没有任务运行时，终端 A 按一次 Ctrl+C，等待退出。若可看后端日志，确认 `DELETE /api/v1/session` 成功。重新执行终端 A 的只读启动命令，再执行终端 B 的健康检查并刷新 RUN。能重新建连且目录已更新，说明会话可再次取得。重新建连本身无法区分主动释放和超时回收。保持第二次启动的 A 运行到阶段 3 结束。

## 2　让真实 Code Agent 自主生成并执行只读策略

终端 B 执行。以下只给自然语言，不传现成策略。每次 `exec` 创建一次 Agent 任务，A 保持同一 SDK 会话。

```bash
scripts/start_pyrobot_agent.sh exec --approve-program \
  '只读验收。先发现能力，再自主生成并执行一段 Python Code Policy。所有业务调用放在策略内。实时查询机型和授权，若允许，读取左臂一次，返回完整状态并用中文报告时间戳、关节数、末端位置、XYZW 四元数和夹爪开度，开度同时给出毫米。缺失项照实报告。禁止运动、扫描、Home、停止和重试。'
```

**预期链路**　先看到 `PyRobot MCP` 健康摘要，再看到 Agent 报告。日志中有 `get_capability_graph` 和 `cap_run_program`。后者的 `calls` 应包含 `pyrobot.get_capabilities` 和 `pyrobot.get_state`，成功时均为 `ok=true`。例如开度若为 0.042 m，报告应为 42 mm。没有开度时保留 null。检查是否与第一阶段的机型、关节名及末端链接一致。

**核对生成的代码与中间结果**　以下命令可在每阶段重复运行。通过事件中的 `policy_file` 找策略，文件编号按整个会话的调用顺序分配，首段未必叫 0001.py。

```bash
.venv-pyrobot/bin/python -I - "$RUN" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for line in (root / "events.jsonl").read_text().splitlines():
    e = json.loads(line)
    print(e["seq"], e["tool"], "ok=", e["ok"], "calls=", e.get("calls"))
    if e.get("policy_file"):
        print((root / e["policy_file"]).read_text())
    for key in ("result", "error", "backend_error", "motion_locked", "image_files"):
        if e.get(key) is not None:
            print(key, e[key])
PY
```

只看到自然语言答复，或只调用了直接 SDK 工具，还不足以证明 Code Policy 生成与执行链路。若无 `events.jsonl`，查看终端 A 的日志写入告警和终端 B 的 MCP 连接、审批及参数校验信息。

## 3　双臂状态、六维力、RGB-D 和跨策略数组复用

在终端 B 发出一个任务，要求在同一服务会话内执行两段策略。中途不要重启 A。确认相机名与能力表一致，若没有 head，请按授权设备名调整。

```bash
scripts/start_pyrobot_agent.sh exec --approve-program \
  '只观察，禁止运动、扫描、Home、停止和重试。自主生成并执行两段 Code Policy，业务调用都放在策略内。第一段按授权各读取一次双臂状态、双臂原始六维力，只拍一帧 head。检查每次 success。返回字典，顶层 states 和 wrenches 保存双侧数据，rgb 和 depth 保存原始数组，同时返回时间戳、内外参、有效深度占全图比例 fraction 和有效深度中位数 median_m。有效像素必须有限且大于零。第二段使用第一段返回的 depth 引用和 load_array 计算有效深度均值，直接返回米制标量，不重拍、不再请求设备。若缺少深度或无有效像素就报告原因并停止复用。分别报告两侧时间戳、力和力矩、坐标系、图像尺寸和三项深度统计。'
```

| 核对内容 | 预期结果 |
|---|---|
| 双臂 | 左右顺序固定，两侧各有实测位姿、关节、开度和采样时间。时间戳可以不同 |
| 六维力 | 各侧返回 force、torque、frame_id、可空时间戳。保持原始读数，不作力控结论 |
| RGB-D | RGB 为 uint8 H×W×3，深度存在时为 float32 H×W，单位 m。内外参允许为空 |
| 跨策略 | 第一段返回 depth 的 ref、shape、dtype、nbytes。第二段策略代码使用该 ref，calls 为空，两段合计只采图一次 |
| 统计 | fraction 在 0 到 1 之间，均值和中位数可从同一个 .npy 独立复算 |

若缺少授权、深度为 null、数据源离线或没有有效像素，记录未验证的子项。不要将缺失值当作零，也不要用模拟值补齐。

### 本地独立核对深度统计

下面的命令只读本地文件，要求第一段按指定字段名返回。将输出与 Agent 的 fraction、median_m 和第二段均值核对，允许显示时的四舍五入。

```bash
.venv-pyrobot/bin/python -I - "$RUN" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1])
events = [json.loads(s) for s in (root / "events.jsonl").read_text().splitlines()]
for e in reversed(events):
    result = e.get("result")
    if e["tool"] == "cap_run_program" and isinstance(result, dict) and "depth" in result:
        break
else:
    raise SystemExit("没有找到包含 depth 的策略结果，请核对本次策略及日志目录")
desc = result["depth"]
if not isinstance(desc, dict) or not desc.get("ref"):
    raise SystemExit("本次没有可复算的深度引用")
d = np.load(root / "arrays" / (desc["ref"] + ".npy"), allow_pickle=False)
assert list(d.shape) == desc["shape"] and d.dtype.str == desc["dtype"] and d.nbytes == desc["nbytes"]
v = d[np.isfinite(d) & (d > 0)]
print("policy", e["policy_file"], "ref", desc["ref"], "shape", d.shape, "valid", v.size)
if not v.size:
    raise SystemExit("没有有效像素")
print("fraction", v.size / d.size, "median_m", float(np.median(v)), "mean_m", float(np.mean(v)))
PY
```

`images/` 存 RGB PNG，`arrays/` 存明确放入策略返回值的原始数组。JPEG 只供预览。关闭服务后文件保留，旧 ref 失效。默认日志不包含完整自然语言对话，必要时另存终端 B 的任务和最终报告。图像和状态可能包含现场信息，按现场数据要求保存。

### 3B　从 MCP 图像自主定位可见表面点

沿用阶段 3 的只读服务。选择无人同时操作的时段，维持机器人和场景静止。确认头部相机能看见清晰的独立物体且画面可发送给模型。无需手工附图、提供示例代码或指定像素。若有其他人操作或设备状态明显变化，保留已有记录，暂停新增采图。

```bash
scripts/start_pyrobot_agent.sh exec --approve-program \
  '真机只读，先检查运动已禁用。禁止运动、扫描、Home、夹爪控制、stop 和重试。只使用 get_capability_graph 和 cap_run_program。第一段策略仅用 head 拍一次，返回完整 SDK Result。观察本次 MCP 预览，描述可辨认物体和遮挡，自主选择一个清晰静物的可见表面内部像素。第二段策略用第一段返回的 RGB 引用调用 load_observation，直接读取同帧内参和位姿，不抄写标定数值。用原图核对像素列 u、行 v，检查 7×7 邻域有限正深度。若可靠，用中位光轴深度和归一化 XYZW 姿态计算 base_link 坐标，返回目标描述、u、v、有效数、深度范围、中位数和 XYZ 米。看不到图像、标定缺失或证据不足时报告原因并停止，不猜坐标。'
```

核对两段策略和现场图。首次采图应有一条 `pyrobot.capture`，随后 `calls=[]`。核对第二段使用的引用与第一段的 `result.data.rgb.ref` 一致。检查所选像素落在目标内部，预览若缩放须映射回原图。按 `depth[v,u]` 周围的原始数据复核统计与同帧外参。复算一致只验证数学换算，实际定位精度需另用已知基座坐标的参照物测量。

升级后需重新核对现场后端版本与能力。S2 状态中的 `opening_ratio=None` 不影响米制 `gripper_width`。若反馈缺失或 `/mc/sdk/robot_state` 超时，保留错误和时间戳，暂停运动验收。只读采图使用 `capture`，不得用会移动手臂的 `observe_area` 替代。

## 4　现场监督下的单夹爪测试

**从这里开始会开放真实运动。** 先完成现场风险评估，确认作业区域、防护、机器人型号、空夹爪、独立硬件急停及监督人员。SDK 没有碰撞检测、路径保证或 Workbench 二次确认。由现场负责人给出允许的目标、时长和验收容差。参考SDK 随附的原版接口手册 `API.md`与[机器人现场验收的一般原则](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4)。

终端 A 先在空闲时退出只读服务，确认释放后再启动。此开关会开放后端授权的全部运动能力（包括主动观测和扫描），无法只开放某一只夹爪。

```bash
.venv-pyrobot/bin/python -I -m cap_harness.pyrobot.server \
  --backend-url "$PYROBOT_URL" \
  --expected-model ubt_cruzr_s2 \
  --port "$ASPIRE_PYROBOT_PORT" \
  --log-dir "$PWD/outputs/pyrobot-runs/s2-supervised" \
  --allow-motion
```

终端 B 重新核对 `/health` 和本次日志目录。若 `motion_enabled` 为 false，核查 stop 和所需动作接口是否授权。其值为 true 也要逐项确认 `set_gripper` 和被测侧的 `gripper_limits`。

```bash
curl --noproxy '*' -fsS "$HEALTH_URL" | .venv-pyrobot/bin/python -m json.tool
RUN="$(curl --noproxy '*' -fsS "$HEALTH_URL" | .venv-pyrobot/bin/python -c 'import json,sys; print(json.load(sys.stdin)["log_dir"])')"
cat "$RUN/session.json"
scripts/start_pyrobot_agent.sh '本轮只查询能力和双臂状态。列出允许的夹爪范围、当前实际开度、采样时间和可用运动接口，等待我提供现场确认的参数。禁止执行任何运动、扫描、Home 或停止。'
```

这会打开交互式 Codex。保持交互，逐项核对工具调用。不要使用 `exec --approve-program` 预授权真机运动。审批设置可能因本机配置不同，不能依赖每次都有弹窗。

**给 Agent 的输入模板**　方括号由现场填写，沿用同一交互会话。只在准备好执行时才发送第二条。

1. 「请基于最新状态拟定一段只控制[侧别]空夹爪的策略。目标[开度] mm，用时[秒] s，到位允许误差[容差] mm。先展示代码和单位换算，暂不执行。参数不全或越界就停止。」
2. 「仅执行刚才核准的一次夹爪动作。先重读状态，若开度缺失、条件变化或目标已在容差内就不发动作。动作成功后读取新的双臂反馈，报告前值、目标、实测、误差和另一侧变化。失败或状态未知时不重发，不移动手臂，不自动恢复。」

**通过标准**　若目标确需变化，日志应有一次 `set_gripper`，两次状态读取分别在动作前后。检查新的采样时间、实测误差和现场观察。示例算术为目标 30 mm、实测 29.6 mm、绝对误差 0.4 mm，是否达标由现场容差确定。若本来已在容差内且跳过动作，记录为未验证运动链路。动作成功不能证明抓取成功。

## 5　逐项验证单臂、双臂、扫描与条件任务

沿用阶段 4 的服务与交互会话。每次只选一项，先展示拟执行策略，核对后再单独发执行指令。不得把下表整段交给 Agent 连续执行。位姿采用 base_link，长度 m，角度 rad，四元数 XYZW。变化量以实际开始时的反馈为准，重复相对运动会叠加。

| 子项 | 给 Agent 的输入模板 | 输出与通过标准 |
|---|---|---|
| 5A 单臂相对运动 | 读取[侧别]当前位姿，保持朝向，按已核准的基座系增量[dx,dy,dz]米，用时[秒]，只执行一次并复读双侧反馈 | 一次 move_by_pose。给出初始、目标、实测、各轴误差和朝向变化，与现场容差比较 |
| 5B 单臂绝对运动 | 根据重新核准的[目标 x,y,z,qx,qy,qz,qw]及[秒]执行一次绝对运动，前后读取反馈 | 一次 move_to_pose。检查位置误差和姿态角误差。不可擅自回到旧位姿，q 与 −q 表示相同朝向 |
| 5C 双臂 | 读取双方状态，按已核准的左右两个目标和共用时长，发一次双臂运动，分别核对两侧反馈 | arm 为 dual，目标顺序为左、右。两侧都有新反馈并分别达标。单侧成功不算双臂通过 |
| 5D 扫描和点云 | 底盘保持静止，使用核准的[水平范围、垂直范围、步长]各弧度值，仅扫描一次。成功后读取全量和[边界框]内点云，返回原始 XYZ、可用 RGB 和点数 | start_global_scan 会移动头部和腰部。只在本次成功后用 get_scene_point_cloud。XYZ 为 N×3，裁剪点逐轴在闭区间内，颜色可空。空云不代表无障碍，扫描失败不能沿用旧场景 |
| 5E 条件分支 | 拍一帧，按指定感兴趣区域及[阈值]计算有限正深度。先只报告是否触发，不运动。若数据缺失则报告无法判断 | 先验证触发与不触发两种输入。需要实动时另行确认阶段 4 的空夹爪目标，重新测量并核对条件。未触发或证据不足为零动作，触发最多一次并复读。深度阈值不作防撞依据 |

扫描后若底盘移动或不确定，弃用旧点云。任何失败都先保留 `calls`、`backend_error`、实测状态和日志，查明原因后再决定下一项。不要用 Home 作为默认收尾。

## 停止与故障判断

- 任务完成后，在确认设备空闲时退出终端 B 的交互，再在 A 按一次 Ctrl+C。B 的一次性任务结束不会关闭 A。若操作仍在执行，另一个连接同一服务的 MCP 客户端可以调用已开放的 `cap_sdk__stop`。不要另建 Robot。对现场危险按现场流程使用独立硬件急停。
- `motion_locked=true` 表示 ASPIRE 本地禁止新运动。软件 stop 针对后端当前操作，不能证明物理静止，也无法撤回尚未登记的请求。`MOTION_STATE_UNKNOWN`、`INTERVENTION_REQUIRED` 或通信超时时禁止自动重发，先由现场人员核实。不要靠重连绕过人工介入。
- 停止失败时先看 A 的 stderr。原操作持续 running 时，服务可能继续持有会话，`_shutdown_stop` 记录和释放会话可能延迟到退出清理。不要把端口关闭当成设备已经停止。
- `logging_error` 表示日志失败。`array export failed` 表示结果传输失败。先查各条 `calls[].ok` 和实际反馈，即使外层 `ok=false` 也可能已经执行运动。
- 端口被占用时先确认已有服务的状态和操作者。若改用其他 MCP 端口，在 A 和 B 设置相同的 `ASPIRE_PYROBOT_PORT`。只有确认旧会话已释放后才重启。
