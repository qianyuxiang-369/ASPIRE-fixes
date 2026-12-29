# G1-swap 仿真实验

ASPIRE 的 `scripts/pyrobot_experiment.py` 负责在线执行、跨轮反馈和无模型回放。`scripts/pyrobot_g1_swap.py` 为每轮新建本地仿真，调用同一个执行器，结束后独立评分并按需录像。`scripts/pyrobot_swap/` 中的设备扩展继承官方 `MujocoG1`，通过 `create_app(robot=...)` 注入。资产直接读取官方 SDK 仓库的 `examples/G1-swap/scene.xml` 和关联文件。无需在上游仓库安装补丁。

## 依赖和启动

按 [PyRobot 环境说明](pyrobot.md) 准备独立的客户端和 MuJoCo 环境。验收使用 SDK `200fcbd`、Backend `9359b6d`、rosbridge `301c880`。使用 `scripts/install_pyrobot_sdk.sh --all` 安装依赖并导出场景文件。可在两个终端设置 `PYROBOT_REPOS` 指向同时包含三个原版仓库的目录。

## 用 ASPIRE 执行冻结策略

从 ASPIRE 根目录运行。每场在本机独立启动 G1-swap、官方 Backend 和 simple 求解器，端口自动分配。求解器使用 100 次迭代、阻尼 0.0002。策略使用 PyRobot 的 SDK 策略语法，结束时给 `result` 赋值。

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

## 原生 Fix Loop

### 只输入任务

准备好上述依赖后，在 ASPIRE 根目录启动支持独立子代理的 Codex，输入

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
