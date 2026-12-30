# G1-swap 仿真实验

原生视觉、过程反馈、抓取与运动规划的开发顺序和验收条件见 [P7 实施与验收计划](pyrobot-p7.md)。新增的场景建模、Contact-GraspNet、G1 cuRobo 及独立回放见 [P8 操作指南](pyrobot-p8.md)。

ASPIRE 的 `scripts/pyrobot_experiment.py` 负责在线执行、跨轮反馈和无模型回放。`scripts/pyrobot_g1_swap.py` 为每轮新建本地仿真，调用同一个执行器，结束后独立评分并按需录像。`scripts/pyrobot_swap/` 中的设备扩展继承官方 `MujocoG1`，通过 `create_app(robot=...)` 注入。资产直接读取官方 SDK 仓库的 `examples/G1-swap/scene.xml` 和关联文件。无需在上游仓库安装补丁。

## 依赖和启动

按 [PyRobot 环境说明](pyrobot.md) 准备独立的客户端和 MuJoCo 环境。验收使用 SDK `200fcbd`、Backend `9359b6d`、rosbridge `301c880`。使用 `scripts/install_pyrobot_sdk.sh --all` 安装依赖并导出场景文件。可在两个终端设置 `PYROBOT_REPOS` 指向同时包含三个原版仓库的目录。

## 用 ASPIRE 执行冻结策略

从 ASPIRE 根目录运行。每场在本机独立启动 G1-swap、官方 Backend 和 simple 求解器，端口自动分配。求解器使用 100 次迭代、阻尼 0.0002。策略使用 PyRobot 的 SDK 策略语法，所有路径都要给 `result` 赋值。`run-batch` 在启动工作进程前先检查整份策略的语法、SDK 签名、可选视觉函数及跨会话引用。预检失败不会启动仿真或覆盖既有批次记录。运行时仍检查实际权限和数据。

```bash
export MUJOCO_GL=egl
cap=.venv-pyrobot/bin/cap-harness
task=(--benchmark pyrobot-sim --suite g1_swap --task-id 2 --program frozen.py)
"$cap" run "${task[@]}" --seed 0 --output-root outputs/swap/single
"$cap" run-batch "${task[@]}" --seeds 51-53 --workers 3 --output-root outputs/swap/batch
.venv-pyrobot/bin/python -IB .claude/skills/iterative-debugging/scripts/run_validation.py \
    --cap-harness "$cap" "${task[@]}" --gpu 0 --workers 2 --seeds 1 2 \
    --output-root outputs/swap/validation --resume
```

任务 0～3 分别为定位双罐、抬起放回、红罐搬运、双罐换位。定位仅开放观测，输出 `red` 和 `black` 的三维基座坐标，单位米。使用 saved 模式，种子 0 对应原始工位。正整数按 PCG64 重建初态。第 1 版在平面内各轴扰动柜体 ±10 mm、两罐相对柜体各 ±15 mm，左臂第二关节 ±2°，质量与惯量、滑动摩擦各 ±10%。搬运目标随柜体平移。每场 `run.json` 的 `simulation` 记录具体条件和仿真摘要。

默认运动预算为 150000 个 2 ms 步，初始化沉降和末尾 1 秒稳定性检查单独计时。头部使用标定分辨率 1280×800。默认保留 15 fps 全景视频，`--no-videos` 可关闭。每场查看 `media/`、50 Hz 的 `episode/steps.jsonl`、`source/program.py`、`pyrobot/run/` 原始 SDK 记录及 `evaluation/protocol.json`。在 `outcome.json` 中，program_ok 表示执行正常，task_success 是独立任务评分，protocol_success 要求两者同时成立。批量命令按产出记录的场次数返回状态，成功率看 `batch.json`。需要分场续跑时使用验证脚本的 `--resume`。

## 可选视觉与执行反馈

扩展默认关闭。派发前设置环境变量，独立 worker、单场执行、批量回放和协调端验证沿用同一环境。启用分割前确认本机已有 [SAM3 服务](../scripts/supervise_services.sh)。使用同一版本的服务和权重，将实际权重版本写入 `ASPIRE_PYROBOT_SAM3_REVISION` 以区分续跑指纹。这个值由实验者声明，程序不会校验远端权重。

下例只做本地仿真定位，直接回放[已归档的策略](../reports/pyrobot/g1-swap/p7/p7.1/locate.policy)，不调用大语言模型。

```bash
export ASPIRE_PYROBOT_VISION=1 ASPIRE_PYROBOT_FEEDBACK=1
export CAP_HARNESS_SAM3_URL=http://127.0.0.1:8114
MUJOCO_GL=egl .venv-pyrobot/bin/cap-harness run --benchmark pyrobot-sim \
  --suite g1_swap --init-mode saved --task-id 0 --seed 51 \
  --program reports/pyrobot/g1-swap/p7/p7.1/locate.policy --output-root outputs/p7/locate
```

| 策略函数 | 输入和返回 |
|---|---|
| `segment_text(obs, query)` | 原始 RGB 与文本，返回分割集合。先检查 `.ok`、`.error` 及 `.segmentations` 是否非空 |
| `segment_points(obs, [[x, y]])` | 一个位于原图内的正点，横坐标在前。返回同上 |
| `mask_to_point_cloud(obs, segmentation, trim_depth=False)` | 传入上面集合中的单个分割结果，返回 `base_link` 米制点云。可选按光轴深度四分位距过滤离群值 |
| `estimate_geometry(cloud)` | 返回可见点云的 PCA 包围盒、位姿和尺寸。局部表面估计存在遮挡偏差 |
| `measure_surface(observations, height, tolerance=0.003)` | 输入一个或多个静态场景观测和基座系高度（米），按连通面积估计最大水平片区。返回轴对齐范围、可见中心、裁切边 `clipped` 与证据不足的边 `uncertain`。不能把遮挡后剩余的中心当作整张面的中心 |

视觉函数使用同一份 SDK Observation，不额外拍照。以相机名和时间戳关联帧。缺深度、内参或相机位姿时仍可分割 RGB，三维投影会报告缺项。深度须已配准，尺寸一致不保证配准正确。无效深度在算法副本中置零。关闭视觉后，原有纯 SDK 策略照常工作。能力图中的 `sdk_policy.vision` 说明函数签名和结果字段。

开启反馈后，`trace/calls/*/output.json` 中的 `activity` 按程序内调用次序编号，包含参数、耗时和可用的返回摘要。仅开启视觉时只记录算法调用。运动任务的 `evaluation/protocol.json` 额外包含 `events`。在开发集用 `.venv-pyrobot/bin/python -IB experiments/pyrobot/feedback.py RUN_DIR [...]` 汇总，传入含 `outcome.json` 的单场目录。用 `program` 和 `call` 对应调用，用 `sim_s` 对照录像。末尾稳定性检查期间的事件可能没有对应调用。

`released_on_support` 表示夹持结束后物体获得支撑且机器人已不再接触。它不保证稳定。若该时刻位置合格，后续第一次越界时记录 `left_goal_after_release`。若原先处于目标外，偏离释放点超过容差时记录 `post_release_drift`。相对手掌位移只描述对向接触期间观测到的最大变化，不能单独证明滑落。评测证据只用于执行后的复盘，不进入策略返回值。对照协议见 [P7 计划](pyrobot-p7.md)。

## 可选的 G1 离线规划与轨迹回放

`ASPIRE_PYROBOT_PLANNING=1` 为策略提供三个无运动函数。它们只接收显式输入，子进程在 `.venv-pyrobot-mujoco` 加载 G1 URDF、机器人和手部几何，不读取场景物体状态。无需 cuRobo 服务。适用范围见[运动学预检](pyrobot-preflight.md#策略内的候选检查)。

| 函数 | 约定 |
|---|---|
| `axial_grasps` | 从候选抓取中心、轴方向、调用方提供的工具标定采样一组 TCP 位姿。仅适合轴向抓取假设成立的物体 |
| `plan_paths` | 从单臂状态和候选 TCP 序列筛选完整关节路径。默认固定候选，只有显式 `swivel=True` 才允许保持工具 X 方向在不同候选间换角。障碍来自调用方，支持按段追加障碍、指定允许绕行的段和关节余量 |
| `plan_view` | 用同一姿态下的腕部标定、臂状态和待观测点筛选可见视角。也接受 `Surface` 的不确定边。结果为预测，移动后须重新观测 |

两类规划均返回 `PathPlan`。无完整方案时 `ok=False`，查看 `diagnostics`，不会执行前缀。成功时 `poses`、`waypoints` 和 `segments` 分别给出 TCP、对应的参考关节和每段的**全部**关节点。只取段末会丢掉绕行点。工具不选择任务顺序、抓握时刻或速度。

排查 `plan_paths` 时，`reachable` 按段给出剩余候选数，索引从 0 开始。失败时末项为 0，`exhausted` 单列这段的逆解拒绝原因、受阻候选数和可能的接触样例。`no_compatible_predecessor` 表示没有满足方向约束的前序候选。`first_block` 记录整个搜索最早遇阻的一个分支，当时可能还有别的分支通过。开启开发反馈时，Fix Loop 摘要优先返回耗尽候选的段号与该段证据。搜索耗尽只描述本次采样，无法证明所有姿态都不可达。

`ASPIRE_PYROBOT_TRAJECTORY=1` 在本仓 G1-swap 仿真设备开启 SDK 原生 `move_joint_trajectory`。保持官方参数、单臂限制和 Backend 校验，在 2 ms 物理步上分段线性插值，按航点执行手部事件。手部模型仅支持左手耦合开合。原 `move_to_pose` 仍沿用平滑插值。两者的速度曲线不同。仿真没有模拟实际设备通信、伺服误差和现场授权。

## 原生 Fix Loop

### 只输入任务

准备好仿真依赖和已登录的 Codex CLI 后，在 ASPIRE 根目录运行。下例在子 shell 中启用完整实验能力，退出后不改变其他任务的环境。仅限仿真。核对本地 SAM3 端口和权重版本后运行。省略四个 `ASPIRE_PYROBOT_*` 功能开关可复现纯 SDK 与受限 NumPy 的范围。

```bash
(
  export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  export CAP_HARNESS_SAM3_URL=http://127.0.0.1:8114
  # 本次实验的权重版本。使用其他服务时填该服务实际加载的版本。
  export ASPIRE_PYROBOT_SAM3_REVISION=fe7ee27713631f19b359d79af1b14a02c454a9b4
  export ASPIRE_PYROBOT_VISION=1 ASPIRE_PYROBOT_FEEDBACK=1
  export ASPIRE_PYROBOT_PLANNING=1 ASPIRE_PYROBOT_TRAJECTORY=1
  .venv-pyrobot/bin/cap-harness pyrobot-fix '把红罐与黑罐的位置互换' \
      --output-root outputs/runs/my-swap --workers 3
)
```

[自然语言入口及工具说明](pyrobot-p9.md)涵盖已注册的中英文单项任务。自然语言先由独立模型调用匹配公开任务，若输入精确任务名或完整公开目标则直接匹配。当前注册 `locate`、`lift`、`transfer`、`swap`。未注册目标需要先定义独立评分。原始目标和完整任务契约一同交给全新作者。入口只创建本地仿真，没有设备地址参数。

默认用 GPT-6.1 Terra、high、每版 4 个仿真进程、最多 8 版含初版。用 `--model`、`--workers`、`--gpu`、`--versions` 设置。相同命令复用同一目录续跑。模型、任务、工况分区、预算、能力或运行指纹改变时，新建目录。需要先冻结多组再统一评测时加 `--develop-only`，所有组选定后去掉此参数再运行。已选定的程序不再调用模型。

| 阶段 | 记录与权限 |
|---|---|
| 观测 | `observe` 返回公开 SDK 契约、双臂状态和相机图像。最多三次 `probe`，只允许观测。返回的小型数值数组在本场展开，跨场不复用引用。 |
| 开发 | `submit` 在新工况前预检。语法或签名未通过的提交不占仿真版本。每版完整执行 51～65。通过 `inspect_trial` 阅读本次自己的开发证据。 |
| 增强反馈 | 可选的 `check_path` 离线检查作者提出的绝对 TCP 目标，每次最多 64 个位姿，每任务 8 次。只报告运动学证据，不返回关节解，不执行动作。 |
| 选版 | `finish` 按[统一规则](pyrobot-study.md#原生-fix-loop-的可选开发反馈)复制已测原文。所有版本和反馈保留。 |
| 独立回放 | 作者退出后检查 66～80，再用原生 `run_validation.py` 验证 1～50。两段都是历史工况。对首版与选定版执行配对新盲测，相同源码只回放一次。 |

启动前默认生成 50 个全新种子，写入 `blind-seeds.json` 并在配置中固定摘要。组间配对时传入同一份 `--blind-seeds 文件.json`，内容为不重复的正整数数组，必须与开发、检查和历史集分离。沿用旧文件复测属于回归。评测阶段在作者进程退出后独立运行。

先读 `assessment.json`。`replicated` 要求开发、检查、历史和新盲测各至少一次通过完整协议。`freeze_eligible` 还要求作者确认测量来源，四区选定策略均未检测到柜体或采样自接触。自审可能有误，仍需在迁移前独立核查来源。仅满足时产生 `frozen/`，其中 `policy.py` 可作为本页单场或批量回放的 `--program`。该门槛只表示有可重复的仿真成功样本，需同时看分母和失败分布。未通过仍会有 `fix_code.py` 和独立评测结果。命令正常退出只表示流程完成。

输入、调用和答复保存在输出目录下的 `router/`（若有）和 `author/`。配置见 `experiment.json`。在 `campaign/pyrobot-sim/g1_swap/task_<id>/` 查看 `development.json`、`code/`、`debug/`、`findings.md`、`selection.json`、`fix_code.py` 和 `validation/`。每场有原文、调用记录、独立评分和视频。原生清单计 `task_success`，部署研究另核对 `outcome.json` 的 `protocol_success`。只有后者要求程序也正常结束。开发通过不能授权真机执行。

### 交互式协调器

单任务使用上方标准入口。需要由协调器分派多个任务时，也可在 ASPIRE 根目录启动支持独立子代理的 Codex，输入

> $iterative-debugging 在 G1-swap 仿真里定位红罐和黑罐，不移动机器人。

也可一次提出多项独立目标。协调器把请求匹配到[已注册任务](../src/cap_harness/pyrobot/tasks.py)，
为每项建立独立上下文，派发首次观测和开发调试，冻结后独立评测。未定义评分的目标需要先补任务契约。
默认开启日志和录像。查看 `outputs/runs/LATEST/progress.md` 跟踪进度，查看每个任务的
`code/CHANGELOG.md`、`findings.md` 和 `validation/runs/*/manifest.json` 核对修订和成绩。
流程结束时可能仍然零通过，不能把 `fix_code.py` 的存在当作验收成功。

自然语言由 [Fix Loop 协调器](../.claude/skills/iterative-debugging/SKILL.md) 理解。
`cap-harness run` 和 `run-batch` 只执行已有程序。仿真无需启动真机 MCP，也无需人工准备初始策略。

### 分步排查

下面展示协调器调用的原生命令。任务目录由协调器初始化，首次观测由独立 worker 执行。

```bash
export PATH="$PWD/.venv-pyrobot/bin:$PATH" MUJOCO_GL=egl
fix=.claude/skills/iterative-debugging/scripts
python -IB -m cap_harness.pyrobot.tasks transfer > tasks.json
python -IB "$fix/init_run.py" --tasks tasks.json --name pyrobot
# 将上一步输出的 RUN_ROOT 赋给当前 shell 变量。下例使用任务 2 和默认分区。
id=(--benchmark pyrobot-sim --suite g1_swap --task-id 2)
dir="$RUN_ROOT/pyrobot-sim/g1_swap/task_2"
python -IB "$fix/dispatch.py" worker "${id[@]}" --gpu 0 --run-root "$RUN_ROOT"
```

把生成的提示文件交给独立 Code Agent，由它按仿真说明自行观测。脚本只准备材料，模型由协调端调度。首版和每次修改都用 `run-batch` 跑同一批开发工况（默认 51～65）。按开发集选择 `fix_code.py`，只测一次未见工况（66～80），不据此调参。最后由协调端执行独立评测（1～50）。

```bash
python -IB "$fix/run_validation.py" "${id[@]}" --gpu 0 --workers 4 \
  --run-root "$RUN_ROOT" --program "$dir/fix_code.py" --resume
```

## 原生 EvoSearch

把 [EvoSearch](../.claude/skills/evosearch/SKILL.md) 的候选生成任务交给独立 Agent。沿用相同任务目标、观测方式和开发工况，候选 A 逐字节复制冻结的 Fix 策略。只向 Agent 提供这一份基线和开发集成绩。各候选分别存为 `$iter/candidate_A/code.py` 至 `$iter/candidate_H/code.py`，迭代目录和最终验证目录独立于 Fix。

```bash
evo=.claude/skills/evosearch/scripts
search="$RUN_ROOT/evosearch/pyrobot-sim/g1_swap/task_2"
iter="$search/iter_00"
python -IB "$evo/evosearch_eval.py" "${id[@]}" --iter-dir "$iter" \
  --sim-gpus 0 --parallel-per-gpu 4 --trial-seeds {51..65}
python -IB "$evo/analyze_evosearch_traces.py" --iter-dir "$iter"
```

从同一目录重跑可复用匹配的已完成试验。只有开发集成功率严格高于 A 才替换基线。通过非特权输入审计后，把选中的文件原样保存到 `$search/evosearch_best_code.py` 再验证。若最终沿用 A，第二次执行只用于核对可重复性。

```bash
python -IB "$fix/run_validation.py" "${id[@]}" --gpu 0 --workers 4 \
  --program "$search/evosearch_best_code.py" --output-root "$RUN_ROOT/evosearch_eval" --resume
```

## 单独启动求解器和独立脚本

以下脚本也支持指定本机求解器。在 ASPIRE 根目录先启动求解器。

```bash
repos="${PYROBOT_REPOS:-$PWD/.venv-pyrobot/repos}"
g1="$repos/pyrobotool_backend/configs/robots/agibot_g1"
PYTHONPATH="$repos/rosbridge" OPENBLAS_NUM_THREADS=1 \
  .venv-pyrobot-mujoco/bin/python -B -m kinematic_solver --backend simple \
  --host 127.0.0.1 --port 18093 --iterations 100 --lambda 0.0002 \
  --profile-path "$g1/profile.json" --urdf-path "$g1/model.urdf" \
  --left-tcp-link Link_hand_l --right-tcp-link Link_hand_r
```

另开终端，在 ASPIRE 根目录先验证固定工位参考策略。若更换端口，在命令中指定 `--solver-port`，集成测试用 `G1_SOLVER_PORT`。参考策略仅用于场景回归和准备姿态，不传给 Agent。

```bash
repos="${PYROBOT_REPOS:-$PWD/.venv-pyrobot/repos}"
b="$repos/pyrobotool_backend"
export PYTHONPATH="$b:$b/src:$b/third_party" MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
sim=.venv-pyrobot-mujoco/bin/python
runner=scripts/pyrobot_g1_swap.py
mkdir -p outputs
out="$(mktemp -d -p outputs g1-swap-XXXXXXXX)"
PYTHONPATH="$PWD/scripts:$PYTHONPATH" "$sim" -B -m pyrobot_swap.evaluate_swap --task swap
"$sim" -B -m pytest -q scripts/pyrobot_swap/test_swap.py
```

## 在线执行、迭代和冻结

将自然语言目标写入 `goal.txt`，允许逐段决策。开发组用 `dev.txt`，要求每轮仅提交一段自包含的策略。两份任务均说明只授权本机仿真，仅使用 CAP 能力图和策略执行工具。以下示例使用本机 Codex 登录，会消耗模型额度。可用 `--provider sub2api` 选择已配置的网关。每轮使用新的输出目录。

```bash
model=gpt-6.1-terra
"$sim" "$runner" --task transfer --ready --model "$model" --prompt goal.txt --out "$out/online"
"$sim" "$runner" --task transfer --ready --model "$model" --prompt dev.txt --out "$out/dev1"
"$sim" "$runner" --task transfer --ready --model "$model" --prompt dev.txt --previous "$out/dev1" --out "$out/dev2"
```

`--previous` 读取已结束且仅有一份程序的上轮记录。下一轮收到上轮程序、调用回执、策略返回的常用诊断字段和可用的终局评分。上一轮图像、数组、关节轨迹和当前场景真值不作为反馈传入。反馈属于开发数据，独立验收时省略该参数。

核对策略和日志后，选择一份完整程序原文冻结。回放只读取该文件，在新会话执行一次，无需模型。对比 `execution.json` 的程序 SHA-256 和回放输入 SHA-256。

```bash
cp "$out"/dev2/run/*/policies/*.py "$out/frozen.py"
"$sim" "$runner" --task transfer --ready --policy "$out/frozen.py" --out "$out/replay" --video
```

## 复用通用入口

对已经启动的基础 G1 或 Flat60 Backend，可直接使用通用入口。下例在两个独立 SDK 会话中生成和回放一份只读观测策略。请先释放其他客户端的独占会话。通用入口不负责重置环境，不自动添加评分或录像，也不启用工位真值。

```bash
client=(.venv-pyrobot/bin/python -I -B scripts/pyrobot_experiment.py --backend-url http://127.0.0.1:18094 --g1-mujoco)
echo '仅限本机仿真。只用能力图和一次 cap_run_program 获取双臂状态与头部 RGB-D，禁止运动。' > "$out/read.txt"
"${client[@]}" --model gpt-6.1-terra --prompt "$out/read.txt" --out "$out/read"
"${client[@]}" --policy "$out"/read/run/*/policies/*.py --out "$out/read-replay"
```

通用入口默认关闭运动，`--g1-mujoco` 要求服务验证仿真身份。无人值守的在线运动还需显式指定 `--allow-motion`，仅适用于通过该验证的仿真。真机操作沿用有监督的独立流程。

## 实验记录和边界

- `execution.json` 保存模式、模型或回放文件哈希、客户端耗时、设备、权限、程序哈希、MCP 状态、调用数和策略诊断。迭代时标明上一轮目录。原始数据见 `run/*/events.jsonl`、`policies/`、`images/` 和 `arrays/`。在线另存输入、Agent 日志和回答，回放另存程序和回复。
- 双罐的 `score.json` 按物体接触、抬升、落位、松手和末尾一秒稳定性判分。任务可选 `lift`、`transfer` 或 `swap`。动作成功、策略自检、物体任务达标需分别报告。脚本退出码不能代替任务评分。
- 默认从场景原始姿态开始。`--ready` 由评测侧先执行三次 SDK 运动，使张开的左手停在红罐正上方约 15.5 cm。评分、录像和客户端计时从准备完成后开始。当前模型仅提供左手联动开合。固定工位测量值和准备姿态均为实验条件，不能证明自主定位或真机迁移效果。
- 主机记录 `states.jsonl` 供 V1 离线渲染。`--video` 生成 `videos/overview.mp4`，须安装 imageio 和 ffmpeg 插件。仿真时间不包含模型思考等待。
