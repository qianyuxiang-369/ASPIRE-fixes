# 通过 PyRobot SDK 接入真机和 G1 仿真

PyRobot 服务持有一个独占的 `pyrobot_sdk.Robot` 会话，在本机无损提供 MCP 工具。策略通过 `cap_run_program(code=...)` 或直接工具 `cap_sdk__<方法名>` 调用 `pyrobot-sdk 0.1.0` 的 12 个标准接口及 3 个 G1 MuJoCo 扩展，不改写坐标系、单位、四元数顺序或夹爪开度，不附加客户端限幅或隐式复检。标准接口受本次会话的 `supported_apis` 和运动权限约束。仿真扩展见下文。

## 按目标选择入口

| 目标 | 使用说明 |
|---|---|
| 用自然语言在 G1-swap 仿真中生成、修订和验证策略 | [自然语言入口](pyrobot-p9.md) · [原生 Fix Loop](pyrobot-g1-swap.md#原生-fix-loop) |
| 启用多视角、抓取生成、G1 规划和无大模型回放 | [P8 操作指南](pyrobot-p8.md) |
| 离线复现已有策略并核对评分 | [P9 修订前后回放](../reports/pyrobot/g1-swap/p9/README.md) · [P6.1 历史策略](../reports/pyrobot/g1-swap/README.md) |
| 控制变量、批量回放和跨轮对照 | [CSV 对照实验](pyrobot-study.md) |
| 离线检查末端目标、归档程序和比对能力 | [运动学预检](pyrobot-preflight.md) · [部署工具](pyrobot-deployment.md) |
| 分阶段接入 ASPIRE 原生算法、验证自主迭代增益 | [P7 实施与验收计划](pyrobot-p7.md) |

前两项只用本机仿真。无需启动真机服务或提供设备地址。离线预检和仿真成绩均不能替代真机验收。

## B4.3 实验基线

标签 `pyrobot-b4.3` 固定了 `src/cap_harness/pyrobot/` 中的适配层、工具说明和策略执行规则，以及 `scripts/start_pyrobot_agent.sh` 中的基础提示词。复现该基线请使用标签内的安装脚本及依赖表，配套 wheel 为 `ebe98355`、后端为 `8143eab` 加随包深度补丁。下文描述当前依赖版本。新任务的目标、参考答案和评分阈值留在实验侧。基线不包含第三方软件包、模型权重或本机配置。

## 首次安装

在 ASPIRE 根目录运行以下命令。首次安装需要 Git、uv 和 [SDK 仓库](https://github.com/pym-alt/pyrobot-sdk) 的读取权限。

```bash
scripts/install_pyrobot_sdk.sh
```

脚本首次检出 `third_party/机器人统一接口/repos/pyrobot-sdk`，从本地 Git 提交安装到独立的 Python 3.10 环境 `.venv-pyrobot`。默认固定为下表的官方提交 `200fcbd`，即使本地检出实验分支也使用该版本。可传入其他提交或分支名。升级到上游 main 时先退出运行中的会话，再执行以下命令。

```bash
git -C third_party/机器人统一接口/repos/pyrobot-sdk fetch origin main
scripts/install_pyrobot_sdk.sh origin/main
```

多个版本均显示 `0.1.0`，复现时记录 Git 提交。ASPIRE 沿用厂商的操作轮询时限 `operation_timeout_s=1800` 秒。`--timeout-s` 仍控制单次 HTTP 请求。

### 复现本版离线验收

下表以 `third_party/机器人统一接口/` 为根目录。B1 和 B2 需要后端仓库，G1 仿真还需要求解器，配套后端已包含深度修复，多视角网格最多允许 256 个视角。以下版本只描述本地验收环境，现场部署需单独核实。

| 本地依赖 | 验收版本 |
| --- | --- |
| `repos/pyrobot-sdk` | Git `200fcbd188db2baaca24d31ff50af95eda1274f1` |
| `repos/pyrobotool_backend` | Git `9359b6d2b297cd710770df74d530644b431cc712` |
| `repos/rosbridge` | Git `301c88093b196697aef2152d8f1c8cd3ac494385` |

## 从 S2 试用版升级

1. 在没有运行中会话时执行上面的安装命令。安装脚本将所用提交写入已安装包的 direct_url.json。用 `.venv-pyrobot/bin/python -I -c 'from importlib.metadata import version; print(version("pyrobot-sdk"))'` 核对版本。服务启动后，`/health`、能力图和 `session.json` 的能力快照也记录客户端版本 `sdk_version` 和 `g1_mujoco`。
2. 本发行包包含客户端、资料和 G1 仿真补丁。SDK 版本不表示现场后端版本。请维护方提供部署的提交或镜像摘要、对应设备配置及验收记录。保留原部署信息以便独立回退。通过 `get_capabilities()` 核实标准权限，未开放的新方法保持隐藏。旧版状态缺少的 `opening_ratio` 由 SDK 读作 `None`。
3. 先按[验收指南](pyrobot_acceptance.md)只读连接，分别核对双臂反馈、相机帧和标定。检查夹爪类型及单位。主动观测会移动手臂，须单独安排运动验收。原先使用双侧 `"open"`、`"close"` 的策略应复查，新版 SDK 会将字符串扩展到两侧。

### G1 MuJoCo 扩展

仿真后端和求解器须另行部署。厂商指南指向 `pyrobotool_backend` 的 `feat/g1-mujoco-unified-sdk` 分支及 `rosbridge` 求解器。下面的命令连接已运行的仿真，默认只读。

```bash
.venv-pyrobot/bin/python -m cap_harness.pyrobot.server \
  --backend-url http://127.0.0.1:18094 --g1-mujoco
```

`g1_mujoco` 和 `motion_enabled` 在能力图的 `capabilities` 中读取。SDK 返回的 `RobotCapabilities` 只含设备自身的字段。仿真扩展独立于标准权限表。CLI 仅在指定 `--g1-mujoco` 时，按发行包示例在建连前读取 `GET /api/v1/bootstrap?workbench=1`，要求 `simulation_engine=mujoco` 且 `selected_robot_id=agibot_g1`。核验失败即退出。SDK 会话也须返回该机型。真机与仿真可能同名，不能只看机型或端口。只读会话可用 `get_skillhand`，写入还需 `--allow-motion` 和 `stop`。常规 S2 与 G1 启动无需此参数，也不会额外读取 bootstrap。嵌入调用方仅在完成同样核验后才可传入 `g1_mujoco=True`。

## 开发环境

ASPIRE 的 PyRobot 适配层、MCP 服务和测试使用 `.venv-pyrobot`，ASPIRE 源码以可编辑方式安装。下文的官方 Backend 离线测试和 FakeRobot 子进程独立使用 `.venv-pyrobot-backend`。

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

可通过 `ASPIRE_PYROBOT_MODEL=gpt-6.1-terra` 选择其他 Codex 模型。仅当设置 `ASPIRE_PYROBOT_PROVIDER=sub2api` 时才使用 Sub2API，并从 `~/.config/aspire/pyrobot-sub2api.key` 读取密钥。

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

`exec` 无法在运行中弹出审批。`--approve-program` 仅对本次会话预先授权 `get_capability_graph` 和 `cap_run_program`，并启用只读文件沙箱。空闲停止可用策略内的 `pyrobot.stop()`。确需独立中断工具时，可显式使用 `exec --approve-program --approve-stop` 额外授权本次会话的 `cap_sdk__stop`。**文件只读不限制 MCP 运动**，只读验收必须连接默认只读启动的服务。

先用 `get_capability_graph` 检查 `capabilities.motion_enabled`、`sdk_policy.methods`、`record_fields`、`record_types`、`constructors`、`numpy` 和 `builtins`。`get_capability_graph` 返回最近一次能力快照，策略里调用 `pyrobot.get_capabilities()` 会实时请求后端并刷新授权。服务单独保留一份快照，策略原地修改返回的列表不会改变缓存或权限。

`sdk_policy.record_fields` 保留原字段名列表，`sdk_policy.record_types` 按安装版本列出各字段的类型，包括继承字段与可空类型。每次调用先检查 `Result.success`，失败时保留原始错误，跳过依赖失败结果的操作。即使成功，也要检查可空字段。缺少深度图时有效率为 `None`，存在非空图但没有有效像素时才是 0。缺少深度、内参或相机位姿时不能仅凭该帧推算基座坐标。策略可用 `np.float32`、`np.float64`、`np.int32`、`np.int64`、`np.uint8`、`np.uint16`、`np.bool_` 指定 dtype 或转换数值。

### 会话诊断

`/health` 的 `service_ok` 表示本地服务可响应。`/health`、能力图、策略及直接工具返回的 `session_status` 包含最近一次观测的 UTC 时间 `observed_at_utc` 和 `state`。读取健康页或能力图均不向后端发请求。

| state | 含义 |
|---|---|
| `last_success` | 初始化查询或最近一次 SDK 业务调用成功。可能已经过时，不保证实时在线。 |
| `unknown` | 最近一次业务调用失败，`error_code` 给出原因，例如采图失败或网络超时。后续成功可更新状态。 |
| `invalid` | SDK 明确报告会话失效。本地锁定运动，健康页 `ok=false`，启动器拒绝接入。 |

以下错误组合表示会话已失效。

- `ROBOT_NOT_READY` 搭配 `Session closed`、`Session expired` 或 `No matching session`。
- 停止或查询操作状态时，`MOTION_STATE_UNKNOWN` 搭配 `Session expired during operation` 或 `No matching session`。

其他 `MOTION_STATE_UNKNOWN`（如 `Unknown operation`）仍会锁定运动，会话状态为 `unknown`。不得自动重发动作。

确认失效后，适配层阻止后续业务请求，后端授权的显式 `stop` 仍可提交。本地能力快照和已保存的数组仍可读取。先核实现场与后台会话状态，再由操作员重启服务。不会自动重连、额外发送心跳或重放策略。仅 SDK 内部心跳失败时，正常服务不会收到通知。

若需要记录 SDK 内部心跳与请求耗时，使用以下命令替代常规服务启动命令，避免并行占用设备。每次使用新的追踪文件。

```bash
.venv-pyrobot/bin/python -I scripts/diagnose_pyrobot.py \
  --trace-file "outputs/pyrobot-runs/requests-$(date -u +%Y%m%dT%H%M%SZ).jsonl" \
  --backend-url "$PYROBOT_URL" --log-dir outputs/pyrobot-runs/diagnostic
```

该脚本仅在本次进程中观察 SDK 0.1.0 的 `Robot._exchange`，并运行原服务。逐行记录 UTC 回包时间、单调时钟起止值、秒级耗时、HTTP 方法、去除查询参数和操作 ID 的路径、成败及错误码。不会记录请求头、会话令牌、请求体或返回数据。可按 `path=/session/heartbeat` 检查心跳。追踪有性能开销，SDK 升级后需复核观测点，正常启动不加载此脚本。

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

每个方法均同时提供直接 MCP 工具 `cap_sdk__<方法名>`（输入 Schema 按已安装 SDK 方法签名自动生成，JSON 对象对应 SDK dataclass，JSON 数组对应列表或元组）以及策略内的 `pyrobot.<方法名>(...)`。机械臂参数 `arm` 支持 `"left"`、`"right"` 和 `"dual"`；双臂一次收发、按 `[左, 右]` 顺序保留各自时间戳，仅 `set_gripper` 的 `"open"` 和 `"close"` 字符串自动广播。

| 策略中的 Python 调用 | SDK 数据和约定 |
|---|---|
| `pyrobot.get_capabilities()` | 实时的机型、授权、手臂、关节顺序、末端、相机和夹爪范围 |
| `pyrobot.get_state(arm)` | `ArmState` 或双侧列表，保留关节、位姿（`base_link`、米、XYZW）、可空 `gripper_width`（米）、`opening_ratio`（S6 比例）和时间戳 |
| `pyrobot.get_raw_wrench(arm)` | `Wrench` 或双侧列表，保留 `force`、`torque`、`frame_id` 和可空时间戳 |
| `pyrobot.capture(camera)` | 原始 RGB、可空对齐深度、内外参、相机名和时间戳 |
| `pyrobot.move_to_pose(target_pose, duration_s, arm, *, joint_reference=None)` | `Pose6D(x,y,z,qx,qy,qz,qw)` 或双侧列表，基座系米、XYZW。G1 单臂可按 `joint_names` 顺序给出 7 个关节参考角，单位弧度 |
| `pyrobot.move_joint_trajectory(waypoints, segment_durations_s, arm, *, hand_events=None)` | G1 单臂一次提交整条轨迹，每个航点给出 7 个绝对关节角（弧度）。1～1000 个航点，每段 0.2～30 秒 |
| `pyrobot.move_by_pose(delta_pose, duration_s, arm)` | `DeltaPose6D(dx,dy,dz,drx,dry,drz)` 或双侧列表，默认分量均为 0，基座系米及旋转向量弧度 |
| `pyrobot.set_gripper(action, arm, duration_s=1.0)` | `"open"`、`"close"`、S2 米制开度、S6 字典 `{"opening_ratio": 0.5}` 或双侧列表。S6 的 0 表示闭合，1 表示张开 |
| `pyrobot.observe_area(camera, duration_s, *, target_point=None, azimuth=None, elevation=None, distance=None, roll=None, camera_pose=None)` | 检查相机 `active_observation`。按光学位姿 `Pose6D` 或目标点 `Vec3` 加方位、仰角指定视角。手臂运动后返回 `Observation`，不自动回位 |
| `pyrobot.get_station()` | [可选仿真工位](#flat60-桌面工位)的原始状态字典，含工件位置和任务判定 |
| `pyrobot.get_skillhand()` | G1 MuJoCo 扩展，保留左右手六轴反馈字典 |
| `pyrobot.set_skillhand(targets, duration_s=1.0)` | G1 MuJoCo 扩展，按 `left`、`right` 传入六轴弧度列表 |
| `pyrobot.start_global_scan(horizontal_range=None, vertical_range=None, horizontal_step=None, vertical_step=None)` | 多视角扫描可能移动头部与腰部。角度和步长为弧度，省略项由后端决定 |
| `pyrobot.get_scene_point_cloud(bbox=None)` | 全量或 `BBox3D(min_xyz,max_xyz)` 闭区间裁剪。两角可用三元组或 `Vec3`。返回 `base_link` 米制 XYZ 和可空 RGB |
| `pyrobot.stop()` | 同一个 `Robot` 的停止请求。只要后端开放 `stop` 即可调用；无论通过独立 `cap_sdk__stop` 还是策略内 `pyrobot.stop()` 调用，都会中断其他正在运行策略的后续运动 |

轨迹中的 `hand_events` 最多 32 个，要求另有 `set_gripper` 权限。每个事件指定从 0 开始且严格递增的 `after_waypoint`、同侧 `arm`、`action`（`"open"`、`"close"` 或 `{"opening_ratio": r}`）和 `duration_s`（0.2～10 秒）。官方 Backend 在该航点等待手部反馈。长轨迹可通过 `cap_sdk__move_joint_trajectory` 直接传参，避免超出策略源码长度限制。适配层不会拆分轨迹或在缺少权限时改用逐点运动。

- 所有 SDK 调用都返回原版 `Result(success, data, error)`。检查 `.success` 后再访问 `.data` 或 `.error.code/message/details`。相对调整视角时从同一相机的 `Observation.camera_pose` 计算光学位姿目标，`ArmState.ee_pose` 供末端运动使用。主动观测成功时由 SDK 读取 `/operations/{id}/result`，直接使用新观测，不再补拍。其余运动方法成功时 `.data` 为 `None`。外层 `ok=true` 表示本次策略或工具执行、全部 SDK 调用和结果导出均成功。策略处理了某次 SDK 失败时，外层仍为 `ok=false`，保留策略的 `result`、逐次 `calls` 和最后一次 `backend_error`。任务是否达成还要看实测反馈。
- 策略支持变量赋值、增量赋值（`+=` 等）、元组解包、四则与幂运算（`**`）、切片、布尔掩码、SDK 字段读取、条件、`for ... in range(...)` 以及 `sdk_policy` 列出的 `np.*` / `np.linalg.*`（含 `np.indices`、`np.inf`、`np.pi`、`np.deg2rad`、`np.rad2deg`、`np.linalg.norm`）和内建函数。数组支持 `.T` 及数值或布尔 `.astype(dtype, *, copy=True)`。所有执行路径都要给 `result` 赋值，可以在顶层预先设默认值。仅在循环内赋值无法保证有结果。每段最多 16384 字符，循环总迭代最多 4096 次。禁止导入、任意方法调用、字段或下标写入和无界循环。
- 预检会拒绝既未提供也未在策略中赋值的名称（如误写的 `true`、`false`、`null`）。不分析每条分支的赋值顺序。预检还覆盖语法白名单、SDK 方法、构造器和 `np.linalg.*` 的参数绑定。含 `pyrobot.get_capabilities()` 时，动态权限在实际调用时检查。普通 NumPy 调用、变量取值、数组形状等仍可能在运行中报错。先完成必要计算，出错后核对 `calls`，不要重发已成功的动作。
- 会话连接、2 秒心跳和退出释放由服务托管，`--timeout-s` 设置单次 HTTP 超时（默认 10 秒）。与原版 SDK 一致：运动操作互斥串行（并发运动返回 `ROBOT_BUSY`），在途运动或扫描期间仍可并发调用只读查询和 `cap_sdk__stop`。收到 `Ctrl+C`（`SIGINT`/`SIGTERM`）时会立刻锁死后续运动，若仍有在途运动会同步发起 `stop()` 中断，防止旧策略在退出期间继续下发动作。不要转发本机端口或与 Workbench 并行占用同一台设备。

### 调试落盘日志（`--log-dir`）

启动服务时传入 `--log-dir outputs/pyrobot-runs/<名称>` 可保存下列调试产物（关闭服务后保留，但已过期 MCP 引用仍不可再通过 `cap_read_array` 读取）。每次启动会自动在 `--log-dir` 下创建独立的时间戳子目录 `YYYYMMDD_HHMMSS_NNN/`（具体路径见 `/health` 的 `log_dir`），复用同一启动命令不会覆盖历史会话：

- `session.json`：启动时间、授权参数与初始能力快照；
- `events.jsonl`：进入 PyRobot 调度并产生记录的调用耗时、参数、`ok`、`calls`、`backend_error`、`session_status`、`motion_locked` 与返回结果（`cap_read_array` 的 base64 块会自动省略以防日志膨胀），以及退出时主动发起 `stop()` 的结果（`_shutdown_stop`）；
- `policies/0001.py`：Agent 提交的每段策略原文；
- `images/`：成功采图时保存的原始 RGB 快照。后续策略对同一数组做原地运算不会更改 PNG 或预览；
- `arrays/`：通过 `result` 导出时的无损 `.npy` 数组。策略原地修改过的数组会保留修改后的值。

调试日志写入失败时仅输出告警到 `stderr` 并在返回中附加 `logging_error`，绝不覆盖 SDK 已经产生的执行结果；`arrays/` 数组导出属于无损传输必需步骤，失败时会明确返回导出错误前缀并保留 `calls`，便于区分运动成功与数据保存失败。退出时 `stop()` 的失败、异常或超时同样记录到 `stderr` 和 `events.jsonl`（不做自动重试）。

### 原始数组与多帧数据

策略内的 `rgb`、`depth`、`xyz` 均为 SDK 返回的原始 NumPy 数组。MCP 为每次成功的 `capture` 或 `observe_area` 附带相机名、调用序号、时间戳和原图宽×高标注的等尺寸 JPEG 预览。JPEG 有损，颜色和深度测量使用原始数组。

某帧 JPEG 编码失败时，回复和事件日志中的 `preview_error` 按帧标签记录原因。其余帧仍可预览，`ok`、SDK 原始结果、数组引用和调用记录保持不变。不可根据缺少预览推断动作失败。

Codex CLI 0.177.4 在同时收到 `structuredContent` 和图像块时可能只转发结构化字段。启动器通过 `X-ASPIRE-Image-Mode: content` 请求兼容模式。仅含图回复省略重复的 `structuredContent`，第一个文本块仍包含完整 JSON，后面依次是相机说明和 JPEG。无图回复和未设置该请求头的客户端保持原格式。直接返回 `load_array(ref)` 会得到数组引用，不能代替采图回复中的预览。

GPT-6 Luna 通过 `functions.exec` 调用 MCP 时，启动器会提示 Agent 在 JavaScript 层分别输出 JSON、相机说明和 `image(block)`。直接 `text(reply)` 会把 JPEG 编成文本，模型收不到可看的图像。客户端显示时仍可能缩放。定位时按原图宽高确定像素列 u、行 v，用同帧 `rgb[v, u]` 核对目标，再取 `depth[v, u]`。跨策略时用 `store` 和 `load` 保留解析后的 JSON，按实际返回结构取出同帧的 `ref`，通过 `JSON.stringify(ref)` 写入下一段 Python 策略。遇到 `unknown or expired array reference` 时，先逐字符核对引用，再检查是否切换过服务会话。

放入 `result` 的数组会以原始字节保存至服务私有临时目录，MCP 返回 `ref`、`shape`、`dtype`、`order` 和 `nbytes`。后续策略使用 `load_array(ref)` 读回只读数组；直接 MCP 工具 `cap_read_array(ref, offset=0, length=65536)` 返回 C 序原始字节的 Base64，按 `next_offset` 读至 `null`，无损保留字节序、NaN 位模式和空数组。标量非有限浮点以 `{"nonfinite": "nan"}` 等标记序列化。正常关闭服务时清理临时目录并使引用失效。

策略里可用 `str(a.dtype)` 查看类型。当前策略拿到的数组 `a` 可直接计算，`load_array` 只接受此前 MCP 结果里的引用字符串。传入数组会提示类型错误，传入未知或过期的字符串才提示引用失效。

### 在下一段策略读取完整相机观测

第一次把 `capture` 或 `observe_area` 返回的完整 `Observation` 放进 `result`，也可以返回包含它的 SDK `Result`、字典或列表。完整观测的 **RGB 数组引用** 同时标识这一帧，不增加 SDK 字段。只返回部分数组时请使用 `load_array`。

例如，第一段执行 `result = pyrobot.capture(camera)` 并保存回复后，检查 `success` 和 `data`，在工具层从这次回复的 `result.data.rgb.ref` 提取字符串。下一段策略用它调用 `load_observation(ref)`，直接得到 SDK `Observation`。以下示例展示工具层如何拼接策略，省去手抄标定参数。

```javascript
const ref = load("frame").result.data.rgb.ref;
const code = `obs = load_observation(${JSON.stringify(ref)})
result = [obs.camera, obs.timestamp, obs.intrinsics, obs.camera_pose, obs.depth is not None]`;
```

同一服务会话内可以反复读取原帧，RGB 和深度为只读数组。缺失的深度、内参或位姿仍为 `None`。读取不会重拍、生成新预览或调用机器人。运动后如需了解当前场景，请重新采集。旧引用在服务退出后失效，即使日志目录仍保留。

### 运动权限与场景有效性

默认只读。**注意：`--allow-motion` 会开放后端 `supported_apis` 授权的全部原生 SDK 运动与扫描接口**（`move_to_pose`、`move_by_pose`、`move_joint_trajectory`、`set_gripper`、`observe_area`、`start_global_scan`）。经核验的 G1 MuJoCo 会话还可用 `set_skillhand`。启用前提是后端同时开放 `stop`。服务端不附加额外位移/时长限制、不改写开度、不拆分双臂、不自动重发。仅在现场确认机型、工作空间、监督和独立硬件急停后启用。

- 整体开合使用 `set_gripper`，用 `get_state` 核对 S2 的 `gripper_width`（米）或 S6 的 `opening_ratio`（0 闭至 1 开）。G1 仿真中的独立指姿用 `set_skillhand` 和 `get_skillhand` 核对各轴弧度，此时整体开度可能为空。执行依赖动作或恢复前先记录目标阶段的实测反馈。缺少证据时标为未验证，恢复结果单独判断。适配层不自动补查。
- ASPIRE 在每段策略内检查此前的 SDK 调用。任一调用返回 `success=False` 后，仍可按会话权限读取反馈、调用 `stop()` 并返回错误。若同段继续请求运动，执行器在下发前中断该段，保留 `calls` 和 `backend_error`。这能防止前伸失败后无条件后退。先核对错误和实测状态，只有会话有效、运动未锁定且恢复条件满足时，才另起策略执行恢复。字段为 `None` 本身不会触发中断。
- S2 多视角扫描会产生真实运动，从扫描到读点云需保持底盘静止。检查本次扫描成功后再读点云。扫描失败或中断可能未回位且保留上一轮场景；物体或手臂移动不会更新场景，空点云也不能证明空间无障碍。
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

## 官方 Backend 离线验收

在项目根目录运行。需要本地三个仓库已包含上表指定的提交。缺少提交时请先在对应仓库执行 `git fetch origin`。

```bash
scripts/install_pyrobot_sdk.sh --all
```

`--all` 同步客户端，并为 Backend 和 MuJoCo 分别准备 Python 3.11 环境。脚本按上表三个提交导出 SDK、Backend 和 rosbridge 所需的 `kinematic_solver`、`robo_rosbridge`，用 `.venv-pyrobot/repos` 指向当前组合。导出文件独立于厂商工作区，切换上游分支不会改变本次仿真环境。Backend 和 rosbridge 的完整提交号可查各自目录下的 `REVISION`。需要复现其他组合时，可用 `PYROBOT_REPOS` 指向包含三个仓库的目录，客户端 SDK 也要安装对应版本。

### B1 运行官方离线测试

保留厂商离线网络限制和超时设置。以下命令用 MuJoCo 环境覆盖相机渲染用例。

```bash
(
  set -eo pipefail
  py="$PWD/.venv-pyrobot-mujoco/bin/python"
  cd .venv-pyrobot/repos/pyrobotool_backend
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
  export PYTHONPATH="$PWD/src:$PWD/third_party:$PWD/pyrobot_mcp/src:$PWD/pyrobot_sdk/src:$PWD/pyrobot_workbench/src"
  G1_RENDER_TESTS=1 MUJOCO_GL=egl "$py" -m pytest -q -p no:cacheprovider
)
```

### G1 空载换位接口验收

使用随 SDK 发布的 `examples/G1-air-swap/trajectory.json`。以下测试只使用本机随机端口，无需启动外部服务。

```bash
(
  r="$PWD/.venv-pyrobot/repos"
  b="$r/pyrobotool_backend"
  e="$r/pyrobot-sdk/examples/G1-air-swap"
  export PYTHONPATH="$PWD/src:$e:$b:$b/src:$b/third_party:$b/scripts:$r/rosbridge"
  export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
  .venv-pyrobot-mujoco/bin/python -B -m pytest -q tests/pyrobot_air_swap.py
  .venv-pyrobot/bin/python -IB -m pytest -q tests/pyrobot_official_e2e.py::test_g1_reference_and_hand_permissions
)
```

- 官方 MuJoCo 未声明整轨迹接口。按官方仿真示例用 `move_to_pose(joint_reference=...)` 回放 111 个航点，在 6 个边界调用 `set_gripper`，逐点比较关节和手部反馈。使用示例缩短的执行时间，不评测真机时序。
- 官方 Backend 配合 FakeRobot 检查一次轨迹调用是否完整传递原始航点、时长和手部事件，并核验非法参数的错误返回。第二条命令用固定的模拟逆解、正解检查参考关节不匹配和未授权的手部事件。以上均为空载验证，不评估碰撞、抓取或带载搬运。

### B2 使用真实 GPT-6 Luna 和官方 FakeRobot

```bash
.venv-pyrobot/bin/python -I -m pytest -q -s tests/pyrobot_official_e2e.py
```

该测试显式调用 Codex CLI 并消耗模型额度。可加 `-k ubt_cruzr_s2` 或 `-k agibot_g1` 单独运行。每个用例在独立子进程复用官方 `tests/test_sdk_backend.py` 的夹具，启用官方网络检查，只监听本机随机端口，不接受外部后端地址。ASPIRE 使用原版 SDK 通过 HTTP 访问厂商应用。厂商夹具在其进程内替换的 HTTP 客户端不会影响 ASPIRE。

两次使用同一条中文任务。Agent 读取能力后自主生成策略，覆盖双臂状态、六维力、头部 RGB-D、双臂绝对位姿、单臂相对位移、按权限操作夹爪、腕部主动观测、扫描、点云和空闲停止。G1 夹具没有授权 `set_gripper`。这里的相机、状态、正逆运动学均为测试数据，不能验证到位、抓取、物理急停或 MuJoCo 灵巧手扩展。

每次在 `outputs/pyrobot-agent/official-<机型>-*/` 保存任务、模型日志、答复、`backend.json`（HTTP 请求和 FakeRobot 调用）及 `run/*/`（会话、策略、事件、图像和无损数组）。原有 Mock 测试继续用于故障注入和合成场景。

## B3 官方 G1 MuJoCo 运动学仿真

从 ASPIRE 根目录操作。求解器和仿真使用独立的 Python 3.11 环境，ASPIRE 和 Code Agent 沿用 `.venv-pyrobot`。下列命令适用于有 EGL 的无桌面主机。无需启动真机 rosbridge 或连接隧道。

首次使用先执行上面的 `scripts/install_pyrobot_sdk.sh --all`。

SDK 的 `examples/G1-swap/run.py` 仍可独立运行。通过 Backend 和 MCP 使用双罐场景时，另见 [G1-swap 实验](pyrobot-g1-swap.md)。扩展和通用策略执行入口在 ASPIRE 中，场景资产直接读取原版 SDK 仓库。

确认 18093、18094 和 18223 端口空闲。以下各终端均从 ASPIRE 根目录启动。第一个终端启动 G1 本机运动学求解器。

```bash
repos="${PYROBOT_REPOS:-$PWD/.venv-pyrobot/repos}"
g1="$repos/pyrobotool_backend/configs/robots/agibot_g1"
env -i PATH=/usr/bin:/bin PYTHONPATH="$repos/rosbridge" OPENBLAS_NUM_THREADS=1 \
  .venv-pyrobot-mujoco/bin/python -B -m kinematic_solver --backend simple \
  --host 127.0.0.1 --port 18093 --profile-path "$g1/profile.json" --urdf-path "$g1/model.urdf" \
  --left-tcp-link Link_hand_l --right-tcp-link Link_hand_r
```

第二个终端启动官方仿真后端。安装新版 SDK 后仍需重启仿真并重新扫描。启动脚本复用安装时导出的 Backend 源码。默认使用标定场景。

```bash
scripts/start_pyrobot_g1_mujoco.sh
```

第三个终端启动 ASPIRE。必须保留 `--g1-mujoco` 以检查后端的引擎和机型。仅在仿真中执行下列带运动权限的命令。

```bash
.venv-pyrobot/bin/python -I -B -m cap_harness.pyrobot.server \
  --backend-url http://127.0.0.1:18094 --g1-mujoco --expected-model agibot_g1 \
  --allow-motion --timeout-s 60 --port 18223 --log-dir outputs/pyrobot-runs/g1-mujoco
```

第四个终端运行真实模型，会消耗模型额度。先核对健康检查返回的 `g1_mujoco`、`motion_enabled` 均为 true，`motion_locked` 为 false。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:18223/health
ASPIRE_PYROBOT_PROVIDER=codex ASPIRE_PYROBOT_PORT=18223 \
  scripts/start_pyrobot_agent.sh exec --approve-program \
  '仅本机 G1 MuJoCo。根据能力图自主生成策略，读取双臂初始状态和左腕 RGB-D，双臂沿基座 X 正向同步移动 5 mm，用时 2 秒。回读状态并复拍左腕，量化位移。达标后按初始末端位姿回位并验证。每步检查成功标志，失败停止，不重复运动。返回完整状态与图像。'
```

退出时先结束 Agent，再依次关闭 ASPIRE、仿真后端和求解器。默认标定场景用关节插值和正向运动学更新姿态，场景有静态参考物、头部和双腕相机。可检验位姿、开度和 RGB-D 反馈。求解器未启用碰撞检查，接触力、持物和装配成功率需另行验证。

S6 灵巧手默认张开时，仿真反馈值直接写回可能因浮点尾差被拒绝。详见 [G1 手部反馈回写复现说明](pyrobot_g1_hand_roundtrip.md)。

### 可选的 G1 仿真录像

只在仿真环境安装编码依赖。不开录像时沿用原启动命令，不需要安装。

```bash
uv --no-config pip install --python .venv-pyrobot-mujoco/bin/python 'imageio[ffmpeg]>=2.34'
```

在第二个终端任选一条替换仿真启动命令。其他终端保持原样。

```bash
scripts/start_pyrobot_g1_mujoco.sh --video-dir outputs/pyrobot-video
G1_SCENE=flat60 scripts/start_pyrobot_g1_mujoco.sh --video-dir outputs/pyrobot-video
```

每次启动打印独立的 `run-*` 目录。一段录像覆盖该后端进程内的所有策略。任务完成后先关闭 Agent 和 ASPIRE，在仿真终端按一次 Ctrl+C，等待 `Video rendering` 打印完成。默认输出 `media/videos/overview.mp4`（1280×720、20 fps），帧数见 `media/video-index.json`。也可指定 `--fps` 和 `--cameras overview head left_wrist right_wrist` 或 `--cameras all`。多视角分别输出 MP4。

运行期间约每 10 ms 在仿真事件循环读取关节和自由物体位姿，写入 `media/states.jsonl`。退出后按最近采样帧重建画面。普通 G1 使用动作期间的实际时间，Flat60 使用仿真时间，省略 Agent 等待。同步物理步进或渲染阻塞期间可能缺帧。录像适合复盘动作，精确时延和接触结果请查看实验日志及工位反馈。

无需重新执行策略即可更换视角。将下方路径换成启动时打印的目录。重渲染根据 `media/simulation.json` 恢复场景并检查后端版本，结果写入独立的 `render-*/media`，保留原录像。

```bash
scripts/start_pyrobot_g1_mujoco.sh --render outputs/pyrobot-video/run-XXXX --cameras all --fps 5
```

### Flat60 桌面工位

沿用上面的独立环境和本机端口。每轮从新启动的仿真后端开始。

1. 求解器命令在 `--backend simple` 后加 `--iterations 100 --lambda 0.0002`。
2. 第二个终端使用 `G1_SCENE=flat60 scripts/start_pyrobot_g1_mujoco.sh`，右手初始已对准握柄。
3. 在第三个终端按下例启动只读服务。只有需要开放仿真运动时才额外加 `--allow-motion`。

```bash
.venv-pyrobot/bin/python -I -B -m cap_harness.pyrobot.server \
  --backend-url http://127.0.0.1:18094 --g1-mujoco --enable-station \
  --timeout-s 60 --port 18223 --log-dir outputs/pyrobot-runs/flat60
```

`--enable-station` 会在验证 G1 MuJoCo 和建立 SDK 会话后调用一次 `get_station()`。工位不可用时启动失败。成功后可通过 `cap_sdk__get_station` 或策略 `result = pyrobot.get_station()` 读取最新的 `Result[dict]`。返回的 `source`、`position`、`target` 为基座系坐标（米），`held` 表示当前抓持，`lift` 和 `transfer` 记录抓持阶段，`place` 和 `stable_s` 反映当前落位和稳定时间（仿真秒）。

**评估视觉定位时省略 `--enable-station`**，避免向 Agent 提供仿真真值。默认不探测或注册该工具。厂商示例使用预对准、接触触发的辅助抓持和释放后的物理模拟，验收范围限于该工位的抓取、搬运、落位。精密装配和真机表现仍需独立验证。
