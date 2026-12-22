# 通过 PyRobot SDK 接入真机

PyRobot 服务持有一个独占的 `pyrobot_sdk.Robot` 会话，在本机无损提供 MCP 工具。策略通过 `cap_run_program(code=...)` 或直接工具 `cap_sdk__<方法名>` 调用 `pyrobot-sdk 0.1.0rc1` 的全部 10 个业务接口，不改写坐标系、单位、四元数顺序或夹爪开度，不附加客户端限幅或隐式复检。实际可调用集合以当前后端 `supported_apis` 和启动参数 `--allow-motion` 为准。

## 首次安装

仓库不分发第三方 SDK 和后端。新机器需先安装 `uv`，并向后端提供方获取 `pyrobot_sdk-0.1.0rc1-py3-none-any.whl`。在仓库根目录运行以下命令，将示例路径换成本地 wheel 的实际路径。

```bash
scripts/install_pyrobot_sdk.sh /path/to/pyrobot_sdk-0.1.0rc1-py3-none-any.whl
```

若 wheel 已放在 `third_party/机器人统一接口/图片和附件/pyrobot-sdk-0.1.0rc1-s2/`，可省略路径。脚本校验 wheel 的 SHA256，在 `.venv-pyrobot` 创建独立的 Python 3.10 环境，按 `uv.lock` 安装 ASPIRE、agent 和 dev 依赖，然后安装本地 SDK。安装过程不会连接机器人。

## 开发环境

PyRobot 开发、服务启动、测试和依赖安装均使用 `.venv-pyrobot`。ASPIRE 源码以可编辑方式安装。

```bash
source .venv-pyrobot/bin/activate
export UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV"
```

新增 PyRobot 专用依赖时使用 `uv pip install --python .venv-pyrobot/bin/python 包名`，并在安装脚本中记录。避免默认 `uv sync` 移除本地 SDK。

## 只读验收

完整步骤和验收标准见 [S2 分阶段验收指南](pyrobot_acceptance.md)。

先确认 Workbench 和其他客户端已释放控制会话。将 `PYROBOT_URL` 设置为当前开发机可达的后端根地址（省略 `/api/v1`）。即使是只读连接也会独占会话，关闭服务后释放会话。

在第一个终端启动服务。默认只读、仅监听本机 8223 端口、不限机型；如需启动时校验特定机型可显式传 `--expected-model ubt_cruzr_s2`。启动本身不会发 Home、扫描、夹爪或其他运动命令。

```bash
.venv-pyrobot/bin/python -m cap_harness.pyrobot.server --backend-url "$PYROBOT_URL"
```

在第二个终端运行 Codex CLI。PyRobot 启动器默认使用 OpenAI 的 `gpt-6-luna`，推理强度为 `high`，不修改全局 Codex 配置。用 `codex login status` 检查登录状态，未登录时运行 `codex login`。模型提供方会接收任务、工具结果和相机预览，真机测试前确认现场允许发送这些数据。

<details>
<summary>可选：通过 Pyromind 使用 DeepSeek Flash</summary>

仅在需要 `deepseek/deepseek-flash` 时设置以下环境变量。若仓库根目录已有网关地址匹配的私有 `.env.llm`，只需执行第一行。密钥文件不要提交。

```bash
export ASPIRE_PYROBOT_PROVIDER=pyromind
export LLM_BASE_URL="${LLM_BASE_URL:-https://token-plan-cn-east-1.pyromind-asia.cn/v1}"
read -rsp 'Pyromind API key: ' OPENAI_API_KEY && echo
export OPENAI_API_KEY
```

启动器优先使用成对设置的环境变量。执行 `unset ASPIRE_PYROBOT_PROVIDER` 后，下一次启动恢复 GPT-6 Luna。

</details>

以下命令创建一次性 Agent 任务。去掉 `exec` 进入交互模式。若服务使用了其他 `--port`，设置同值的 `ASPIRE_PYROBOT_PORT`。

```bash
scripts/start_pyrobot_agent.sh exec --approve-program '读取可用手臂的状态，拍摄头部相机图像，报告实测末端位姿和深度有效比例'
```

`exec` 无法在运行中弹出审批。`--approve-program` 仅对本次会话预先授权 `get_capability_graph` 和 `cap_run_program`，并启用只读文件沙箱。**文件只读不限制 MCP 运动**，只读验收必须连接默认只读启动的服务。

先用 `get_capability_graph` 检查 `capabilities.motion_enabled`、`sdk_policy.methods`、`record_fields`、`record_types`、`constructors`、`numpy` 和 `builtins`。`get_capability_graph` 返回最近一次能力快照，策略里调用 `pyrobot.get_capabilities()` 会实时请求后端并刷新授权。

`sdk_policy.record_fields` 保留原字段名列表，`sdk_policy.record_types` 按安装版本列出各字段的类型，包括继承字段与可空类型。每次调用先检查 `Result.success`，失败时保留原始错误，跳过依赖失败结果的操作。即使成功，也要检查可空字段。缺少深度图时有效率为 `None`，存在非空图但没有有效像素时才是 0。缺少深度、内参或相机位姿时不能仅凭该帧推算基座坐标。策略可用 `np.float32`、`np.float64`、`np.int32`、`np.int64`、`np.uint8`、`np.uint16`、`np.bool_` 指定 dtype 或转换数值。

### 会话诊断

`/health` 的 `service_ok` 表示本地服务可响应。`/health`、能力图、策略及直接工具返回的 `session_status` 包含最近一次观测的 UTC 时间 `observed_at_utc` 和 `state`。读取健康页或能力图均不向后端发请求。

| state | 含义 |
|---|---|
| `last_success` | 初始化查询或最近一次 SDK 业务调用成功。可能已经过时，不保证实时在线。 |
| `unknown` | 最近一次业务调用失败，`error_code` 给出原因，例如采图失败或网络超时。后续成功可更新状态。 |
| `invalid` | 已收到 `ROBOT_NOT_READY` 且消息为 `No matching session` 或 `Session closed`。本地锁定运动，健康页 `ok=false`，启动器拒绝接入。 |

确认失效后，适配层阻止后续业务请求，后端授权的显式 `stop` 仍可提交。本地能力快照和已保存的数组仍可读取。先核实现场与后台会话状态，再由操作员重启服务。不会自动重连、额外发送心跳或重放策略。仅 SDK 内部心跳失败时，正常服务不会收到通知。

若需要记录 SDK 内部心跳与请求耗时，使用以下命令替代常规服务启动命令，避免并行占用设备。每次使用新的追踪文件。

```bash
.venv-pyrobot/bin/python -I scripts/diagnose_pyrobot.py \
  --trace-file "outputs/pyrobot-runs/requests-$(date -u +%Y%m%dT%H%M%SZ).jsonl" \
  --backend-url "$PYROBOT_URL" --log-dir outputs/pyrobot-runs/diagnostic
```

该脚本仅在本次进程中观察 SDK 0.1.0rc1 的 `Robot._exchange`，并运行原服务。逐行记录 UTC 回包时间、单调时钟起止值、秒级耗时、HTTP 方法、去除查询参数和操作 ID 的路径、成败及错误码。不会记录请求头、会话令牌、请求体或返回数据。可按 `path=/session/heartbeat` 检查心跳。追踪有性能开销，SDK 升级后需复核观测点，正常启动不加载此脚本。

### 只读策略示例

以下示例要求后端开放 `capture` 且有 `head` 相机，作为 `cap_run_program(code=...)` 的输入直接提交。策略直接使用服务注入的 `pyrobot`、SDK 构造类和 `np`，不要导入包或另建 `Robot`。

```python
shot = pyrobot.capture(camera="head")
median_m = None
if shot.success and shot.data.depth is not None:
    depth = shot.data.depth
    valid = depth[np.isfinite(depth) & (depth > 0)]
    if valid.size:
        median_m = np.median(valid)
result = {"capture": shot, "median_m": median_m}
```

其他可直接提交的示例见 [双臂状态](../examples/pyrobot/sdk_dual.py) 和 [RGB-D 统计](../examples/pyrobot/sdk_rgbd.py)。

## 原生 SDK 接口对照

每个方法均同时提供直接 MCP 工具 `cap_sdk__<方法名>`（输入 Schema 按已安装 SDK 方法签名自动生成，JSON 对象对应 SDK dataclass，JSON 数组对应列表或元组）以及策略内的 `pyrobot.<方法名>(...)`。机械臂参数 `arm` 支持 `"left"`、`"right"` 和 `"dual"`；双臂一次收发、按 `[左, 右]` 顺序保留各自时间戳，不广播。

| 策略中的 Python 调用 | SDK 数据和约定 |
|---|---|
| `pyrobot.get_capabilities()` | 实时的机型、授权、手臂、关节顺序、末端、相机和夹爪范围 |
| `pyrobot.get_state(arm)` | `ArmState` 或双侧列表，保留关节、位姿（`base_link`、米、XYZW）、可空开度和时间戳 |
| `pyrobot.get_raw_wrench(arm)` | `Wrench` 或双侧列表，保留 `force`、`torque`、`frame_id` 和可空时间戳 |
| `pyrobot.capture(camera)` | 原始 RGB、可空对齐深度、内外参、相机名和时间戳 |
| `pyrobot.move_to_pose(target_pose, duration_s, arm)` | `Pose6D(x,y,z,qx,qy,qz,qw)` 或双侧列表，基座系米、XYZW |
| `pyrobot.move_by_pose(delta_pose, duration_s, arm)` | `DeltaPose6D(dx,dy,dz,drx,dry,drz)` 或双侧列表，默认分量均为 0，基座系米及旋转向量弧度 |
| `pyrobot.set_gripper(action, arm, duration_s=1.0)` | `"open"`、`"close"`、米制开度或双侧列表 |
| `pyrobot.start_global_scan(horizontal_range=None, vertical_range=None, horizontal_step=None, vertical_step=None)` | 头部与腰部运动。角度和步长为弧度，省略项由后端决定 |
| `pyrobot.get_scene_point_cloud(bbox=None)` | 全量或 `BBox3D(min_xyz,max_xyz)` 闭区间裁剪。两角可用三元组或 `Vec3`。返回 `base_link` 米制 XYZ 和可空 RGB |
| `pyrobot.stop()` | 同一个 `Robot` 的停止请求。只要后端开放 `stop` 即可调用；无论通过独立 `cap_sdk__stop` 还是策略内 `pyrobot.stop()` 调用，都会中断其他正在运行策略的后续运动 |

- 所有 SDK 调用都返回原版 `Result(success, data, error)`。检查 `.success` 后再访问 `.data` 或 `.error.code/message/details`。动作成功时 `.data` 为 `None`。外层 `ok` 汇总本次请求中所有调用的成败；即使策略内部分支处理了错误，仍可在 `calls` 和 `backend_error` 看到底层错误记录。
- 策略支持变量赋值、增量赋值（`+=` 等）、元组解包、四则与幂运算（`**`）、切片、布尔掩码、SDK 字段读取、条件、`for ... in range(...)` 以及 `sdk_policy` 列出的 `np.*` / `np.linalg.*`（含 `np.pi`、`np.deg2rad`、`np.rad2deg`、`np.linalg.norm`）和内建函数。末尾顶格写 `result = ...`，或在末尾 `if/else` 每条分支都以 `result = ...` 结束。每段最多 16384 字符，循环总迭代最多 4096 次。禁止导入、任意方法调用、字段或下标写入和无界循环；执行前会完整预检语法、签名（含 `np.linalg.*`）和权限（若策略包含 `pyrobot.get_capabilities()`，则按动态刷新后的授权在运行时校验）。
- 会话连接、2 秒心跳和退出释放由服务托管，`--timeout-s` 设置单次 HTTP 超时（默认 10 秒）。与原版 SDK 一致：运动操作互斥串行（并发运动返回 `ROBOT_BUSY`），在途运动或扫描期间仍可并发调用只读查询和 `cap_sdk__stop`。收到 `Ctrl+C`（`SIGINT`/`SIGTERM`）时会立刻锁死后续运动，若仍有在途运动会同步发起 `stop()` 中断，防止旧策略在退出期间继续下发动作。不要转发本机端口或与 Workbench 并行占用同一台设备。

### 调试落盘日志（`--log-dir`）

启动服务时传入 `--log-dir outputs/pyrobot-runs/<名称>` 可完整持久化本次会话的所有调试产物（关闭服务后保留，但已过期 MCP 引用仍不可再通过 `cap_read_array` 读取）。每次启动会自动在 `--log-dir` 下创建独立的时间戳子目录 `YYYYMMDD_HHMMSS_NNN/`（具体路径见 `/health` 的 `log_dir`），复用同一启动命令不会覆盖历史会话：

- `session.json`：启动时间、授权参数与初始能力快照；
- `events.jsonl`：每次 MCP 调用的耗时、参数、`ok`、`calls`、`backend_error`、`session_status`、`motion_locked` 与返回结果（`cap_read_array` 的 base64 块会自动省略以防日志膨胀），以及退出时主动发起 `stop()` 的结果（`_shutdown_stop`）；
- `policies/0001.py`：Agent 提交的每段策略原文；
- `images/`：每次 `capture` 附带的原始 RGB PNG；
- `arrays/`：通过 `result` 导出的无损 `.npy` 原始数组。

调试日志写入失败时仅输出告警到 `stderr` 并在返回中附加 `logging_error`，绝不覆盖 SDK 已经产生的执行结果；`arrays/` 数组导出属于无损传输必需步骤，失败时会明确返回导出错误前缀并保留 `calls`，便于区分运动成功与数据保存失败。退出时 `stop()` 的失败、异常或超时同样记录到 `stderr` 和 `events.jsonl`（不做自动重试）。

### 原始数组与多帧数据

策略内的 `rgb`、`depth`、`xyz` 均为 SDK 返回的原始 NumPy 数组。MCP 为每次成功 `capture` 附带相机名、调用序号和时间戳标注的 JPEG 预览（最长边 960 像素，仅供视觉预览，不影响原始坐标和内参）。

Codex CLI 0.177.4 在同时收到 `structuredContent` 和图像块时可能只转发结构化字段。启动器通过 `X-ASPIRE-Image-Mode: content` 请求兼容模式。仅含图回复省略重复的 `structuredContent`，第一个文本块仍包含完整 JSON，后面依次是相机说明和 JPEG。无图回复和未设置该请求头的客户端保持原格式。直接返回 `load_array(ref)` 会得到数组引用，不能代替采图回复中的预览。

GPT-6 Luna 通过 `functions.exec` 调用 MCP 时，启动器会提示 Agent 在 JavaScript 层分别输出 JSON、相机说明和 `image(block)`。直接 `text(reply)` 会把 JPEG 编成文本，模型收不到可看的图像。跨策略时用 `store` 和 `load` 保留解析后的 JSON，按实际返回结构取出同帧的 `ref`，通过 `JSON.stringify(ref)` 写入下一段 Python 策略。遇到 `unknown or expired array reference` 时，先逐字符核对引用，再检查是否切换过服务会话。

放入 `result` 的数组会以原始字节保存至服务私有临时目录，MCP 返回 `ref`、`shape`、`dtype`、`order` 和 `nbytes`。后续策略使用 `load_array(ref)` 读回只读数组；直接 MCP 工具 `cap_read_array(ref, offset=0, length=65536)` 返回 C 序原始字节的 Base64，按 `next_offset` 读至 `null`，无损保留字节序、NaN 位模式和空数组。标量非有限浮点以 `{"nonfinite": "nan"}` 等标记序列化。正常关闭服务时清理临时目录并使引用失效。

### 运动权限与场景有效性

默认只读。**注意：`--allow-motion` 会开放后端 `supported_apis` 授权的全部原生 SDK 运动与扫描接口**（`move_to_pose`、`move_by_pose`、`set_gripper`、`start_global_scan`），不再像早期 CAP 兼容层那样仅限受限位移/时长；启用前提是后端同时开放 `stop`。服务端不附加额外位移/时长限制、不改写开度、不拆分双臂、不自动重发。仅在现场确认机型、工作空间、监督和独立硬件急停后启用。

- 扫描会产生真实运动，从扫描到读点云需保持底盘静止。检查本次扫描成功后再读点云。扫描失败或中断可能未回位且保留上一轮场景；物体或手臂移动不会更新场景，空点云也不能证明空间无障碍。
- 无论是独立 `cap_sdk__stop` 还是另一段策略中的 `pyrobot.stop()`，都可以中断在途运动并阻止其他正在运行策略继续发后续动作；已被取消的旧策略若在清理分支里再次调用 `pyrobot.stop()`，仍会向后端发送停止请求，但不会重新获得后续运动权限。停止成功后会话仍可继续使用。确认会话失效、停止失败/抛出异常、任意 SDK 调用（含只读接口）返回 `INTERVENTION_REQUIRED`、运动返回 `MOTION_STATE_UNKNOWN` 或运动抛出异常时会锁定后续运动（`motion_locked=true`），需现场核实并重启服务。
- 与原版 `pyrobot-sdk` 协议边界一致：`stop()` 取消的是后端当前 Operation，无法原子性拦截后端尚未登记的在途 HTTP 运动请求；`motion_locked` 仅表示 ASPIRE 本地禁止提交后续运动，不能证明物理机器人已经静止。软件停止无法替代硬件急停。

## 离线回归

```bash
.venv-pyrobot/bin/python -m pytest -q tests/test_pyrobot.py
.venv-pyrobot/bin/ruff check src/cap_harness/pyrobot tests/test_pyrobot.py tests/pyrobot_agent_e2e.py
```

测试使用本机临时 HTTP 后端、原版 SDK 和 MCP transport，不访问真机。

## 真实 Code Agent 与本机模拟后端

需要本机安装 Codex CLI 并按上文配置模型。下面的测试使用合成 RGB-D 和本机模拟后端，会调用真实模型并消耗额度。

```bash
.venv-pyrobot/bin/python -I -m pytest -q -s tests/pyrobot_agent_e2e.py -k test_visual_localization
```

视觉用例验证模型能通过 MCP 识别红色目标形状、自选像素、复用同帧深度并计算基座坐标。去掉 `-k test_visual_localization` 可运行全部用例。每个用例在本机随机端口启动独立 HTTP 模拟后端、原版 SDK 会话和 PyRobot MCP 服务，通过 `scripts/start_pyrobot_agent.sh exec --approve-program` 发送中文任务并记录产物到 `outputs/pyrobot-agent/`。
