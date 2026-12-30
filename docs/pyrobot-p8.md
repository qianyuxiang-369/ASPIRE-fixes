# 在 PyRobot 仿真中自主生成、验证和回放策略

适用范围是 ASPIRE 的 `pyrobot-sim / g1_swap`。先在[四个已登记的任务](../src/cap_harness/pyrobot/tasks.py)里运行一个。每个任务都有独立评分。中文描述由模型匹配到已有任务，传入登记名或完整标准描述会直接匹配。当前系统不会为目录外目标自动创建场景和评分器。

这里的命令只用本机仿真。不要把实验目录设为在线设备的日志目录。以下示例都从 ASPIRE 根目录执行。

## 第一次运行

按 [SDK 环境说明](pyrobot.md)准备 `.venv-pyrobot` 和 `.venv-pyrobot-mujoco`，确认 `.venv-pyrobot/repos` 对应固定依赖。真实作者还需要可用的 Codex CLI 会话。仿真主进程、SDK 线程和算法服务各自在原环境中运行。`pyrobot-fix` 自行建立本地仿真和求解器，命令中无设备地址。

```bash
(
  export MUJOCO_GL=egl
  .venv-pyrobot/bin/cap-harness pyrobot-fix \
    '根据相机观测给出红罐和黑罐中心在机器人基座坐标系下的三维坐标，不移动机器人' \
    --model gpt-6.1-terra --workers 3 --versions 8 \
    --output-root outputs/pyrobot-study/locate-01
)
```

这个例子只用默认 SDK 和受限 NumPy。功能开关从当前 shell 继承，做基线时应使用未设置下表开关的独立 shell。要使用视觉模型、规划或增强反馈，先完成下一节，再在同一环境中运行以上命令，换一个新的输出目录。`--workers` 控制同一版本并行的仿真实例数。每个任务由一个作者完成，每版使用 15 个开发工况。`--versions` 是最大版本数，允许 1 到 8。推理档为 high。

作者只能使用本次仿真的观测、探针、提交、开发回执和选版工具。框架负责在每次提交前检查代码、运行、记录证据、排名和独立回放。所有实验的探针代码以及策略都由作者自行生成。任务内的 `observe` 返回公开接口、标定、三路图像和 SDK 状态。评分器可以访问仿真状态，其回合结束后的诊断与策略本身可读取的 SDK 数据严格分开。

## 选择算法与服务

所有开关默认关闭。各组可按需要叠加。相同[工具目录](../src/cap_harness/pyrobot/extensions.py)用于作者发现、签名检查、策略解释和离线包核验。

| 设置 | 作者可选择的能力 | 限制 |
|---|---|---|
| `ASPIRE_PYROBOT_VISION=1` | SAM3 文本与点提示分割、掩码反投影、三维几何和水平面测量 | 分割用 RGB，三维要求同帧配准深度、内外参 |
| `ASPIRE_PYROBOT_FEEDBACK=1` | 回合结束后的接触、位移、逆解与搜索证据，作者还可调用 `check_path` | 只影响开发反馈，`check_path` 不给出关节解，也不做碰撞认证 |
| `ASPIRE_PYROBOT_TRAJECTORY=1` | 本地 G1-swap 注册 SDK 整轨接口和航点手部事件 | 原始设备的能力列表不变 |
| `ASPIRE_PYROBOT_PLANNING=1` | `axial_grasps`、`plan_paths`、`plan_view` | G1 标称姿态和单臂检查，其他手臂和持物需另建模 |
| `ASPIRE_PYROBOT_SCENE=1` | `fuse_clouds`、`depth_visibility`、`obstacle`、`collision_scene`、`attach_object`、`plan_scene` | 静态视角、显式障碍。测量规划要有两臂状态、头部位姿和左手开度 |
| `ASPIRE_PYROBOT_GRASPS=1` | `contact_grasps`、`grasp_paths`，同时开启场景工具 | 需 Contact-GraspNet，候选要另做可达性和接触验证 |
| `ASPIRE_PYROBOT_CUROBO_PORT` | `plan_motion`，同时开启场景工具 | 需本机 G1 规划进程。GPU 候选按官方模型和两种几何再次检查 |

### 已有服务与新增进程

已有 SAM3 或 Contact-GraspNet 可直接复用。只有在端口可用、相应环境和权重就绪时，才按[原生服务说明](environments.md)启动缺少的服务。下面是 H100 上的双服务示例，前台服务需独立终端。

```bash
scripts/supervise_services.sh --profile h100 --providers sam3,contact_graspnet
```

G1 的机身姿态、附着物和动态手形与默认规划模型不同。独立的 G1 进程复用 ASPIRE 原生 cuRobo 求解、轨迹解析和诊断，不占用其他 benchmark 的服务。它只绑定本机回环地址。下例使用独立空闲端口 18641。拟合资产需要 `trimesh`，只使用 CPU 几何工具时不必装 CUDA。首次拟合前，在没有运行中试验时检查 `.venv-pyrobot` 的可选包。本次拟合采用 `numpy 1.26.4`、`scipy 1.15.3` 和 `trimesh 4.12.2`。若仅缺可选包，可在该环境单独安装 `uv --no-config pip install --python .venv-pyrobot/bin/python trimesh==4.12.2`。

```bash
repos="$PWD/.venv-pyrobot/repos"
out="$PWD/outputs/pyrobot-models/g1-p8"
mkdir -p "$out"
.venv-pyrobot/bin/python -IB experiments/pyrobot/fit_g1.py \
  "$repos/pyrobotool_backend" "$out/g1.json"
sha256sum "$out/g1.json"
.venv-curobo/bin/python -B experiments/pyrobot/gpu_plan.py \
  "$repos" "$out/g1.json" --port 18641
```

本机两次独立拟合均生成 23 个连杆、1,278 个球，文件 SHA-256 为 `85b3eda7f3f2cdad61a835063c801a3ae90c2a169cc8b8a901cc8287cee6a848`。手部开度和携带体会在调用时更新。模型并未覆盖实体手指间自碰撞。详见[模型证据](../reports/pyrobot/g1-swap/p8/robot/README.md)。

### 开启全部可选工具

在独立实验终端设置。已核对模型时也设置 `ASPIRE_PYROBOT_SAM3_REVISION` 和 `ASPIRE_PYROBOT_GRASPNET_REVISION`，分别记录实际权重来源版本及摘要。它们是操作者的版本声明。球模型摘要会在规划响应时主动核对。服务地址只用于连接，不写入冻结包的版本标识。研究对照使用的确定性抓取服务启动器见[接入验收](../reports/pyrobot/g1-swap/p8/access/README.md)。原生服务可能存在推理随机性。

```bash
export MUJOCO_GL=egl
export CAP_HARNESS_SAM3_URL=http://127.0.0.1:8114
export CAP_HARNESS_GRASPNET_URL=http://127.0.0.1:8115
export ASPIRE_PYROBOT_VISION=1 ASPIRE_PYROBOT_FEEDBACK=1
export ASPIRE_PYROBOT_PLANNING=1 ASPIRE_PYROBOT_TRAJECTORY=1
export ASPIRE_PYROBOT_SCENE=1 ASPIRE_PYROBOT_GRASPS=1
export ASPIRE_PYROBOT_CUROBO_PORT=18641
export ASPIRE_PYROBOT_CUROBO_REVISION="$(sha256sum outputs/pyrobot-models/g1-p8/g1.json | cut -d' ' -f1)"
.venv-pyrobot/bin/cap-harness pyrobot-fix '把红罐和黑罐的位置互换' \
  --model gpt-6.1-terra --workers 3 --versions 8 \
  --output-root outputs/pyrobot-study/swap-01
```

能发现工具只说明启用了对应契约。实际使用要看策略和执行日志。供给不完整、服务超时、无候选、无可行路线和抓持失败要分别核对。开启某项能力并不保证作者会调用。

## 读取结果、续跑与独立回放

相同配置重发命令会复用同一目录。能力、任务、预算、分区、实现或服务版本改变时应新建目录。多组对照可先用 `--develop-only`，等全部作者提交选版，再去掉此参数做独立评测。用 `--blind-seeds` 指向同一份事先封存的 JSON 整数列表，要求互异、为正且避开既有分区。独立评测不调用作者。

| 文件或目录 | 能核实什么 |
|---|---|
| `experiment.json`、`tasks.json`、`blind-seeds.json` | 模型、任务匹配、能力、工作流和工况。盲测种子只供评测进程 |
| `author/` | 发给作者的输入、工具调用、模型回执与最终答复。包含图像和运行路径，分享前审查 |
| `campaign/pyrobot-sim/g1_swap/task_*/` | `code/`、`development.json`、`debug/`、`findings.md` 和 `selection.json`。发生失败也保留 `fix_code.py` |
| 单场 `run-*/` | `source/program.py`、`pyrobot/run/*/events.jsonl`、`media/videos/overview.mp4`、`evaluation/protocol.json` 以及 `outcome.json` |
| `assessment.json`、`frozen/` | 首版和选定版独立成绩、风险记录、冻结资格。失败或有接触标记的样本不自动进入仿真候选包 |

使用 `outcome.json` 中的 `protocol_success` 作为完成指标。`program_ok` 可能包括安全放弃或未执行任何抓取的情况。选版首先看开发工况任务成绩和程序正常数，继而看综合成功、碰撞与阶段进展，最后看语法树规模。所有版本失败时保留诊断进展。打包至少要求开发、复核、历史和新盲测各有一次综合成功，且这些分区没有记录到柜体或自接触风险。这是最低的仿真入选条件。跨布局、可靠性以及部署兼容性另外报告。

在保留原能力开关和服务的前提下，冻结包可直接交给 ASPIRE。示例使用上一节的交换目录，只有存在且摘要匹配的包才会回放。任务号由 `tasks.json` 读取，定位、抬升、搬运、交换分别为 0、1、2、3。没有调用大语言模型。

```bash
(
  set -eu
  run=outputs/pyrobot-study/swap-01
  test -f "$run/frozen/manifest.json"
  task_id=$(.venv-pyrobot/bin/python -IB -c \
    'import sys,json;print(json.load(open(sys.argv[1]))[0]["task_id"])' "$run/tasks.json")
  .venv-pyrobot/bin/python -IB -c \
    'import sys;from pathlib import Path;sys.path.insert(0,"experiments/pyrobot");from deployment import verify_bundle;verify_bundle(Path(sys.argv[1]))' "$run/frozen"
  .venv-pyrobot/bin/cap-harness run --benchmark pyrobot-sim --suite g1_swap \
    --init-mode saved --task-id "$task_id" --seed 51 --max-steps 150000 \
    --program "$run/frozen/policy.py" --output-root "$run/standalone"
)
```

若策略调用视觉模型或 GPU 规划，回放仍需这些算法。单场 seed 51 用于核对运行环境，不能计作新盲测。改变 `ASPIRE_PYROBOT_LAYOUT_YAW_DEG` 会改变物体围绕两者中点的位置布局，搬运终点和柜体保持不变。做新实验请用新目录并单独统计布局。

## 后续核验

先看[分阶段实验记录](../reports/pyrobot/g1-swap/p8/README.md)、[P7 基线](../reports/pyrobot/g1-swap/p7/p7.5/README.md)和[离线迁移核对](pyrobot-deployment.md)。本阶段没有建立真实设备会话。实测场景建模需要配准、标定、可用手部状态和有效姿态，携带体依赖目标相对工具保持静止。遮挡处仍可有未知体积，离散碰撞检查仍可能漏检。实验结论不构成硬件执行许可。

正式结果见 [P8.6 对照与回放](../reports/pyrobot/g1-swap/p8/trial/README.md)。原布局通过的程序仍需独立核对新工位。
