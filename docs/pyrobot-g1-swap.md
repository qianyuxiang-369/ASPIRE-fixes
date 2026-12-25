# G1-swap 仿真实验

ASPIRE 的 `scripts/pyrobot_experiment.py` 负责在线执行、跨轮反馈和无模型回放。`scripts/pyrobot_g1_swap.py` 为每轮新建本地仿真，调用同一个执行器，结束后独立评分并按需录像。`scripts/pyrobot_swap/` 中的设备扩展继承官方 `MujocoG1`，通过 `create_app(robot=...)` 注入。资产直接读取官方 SDK 仓库的 `examples/G1-swap/scene.xml` 和关联文件。无需在上游仓库安装补丁。

## 依赖和启动

按 [PyRobot 环境说明](pyrobot.md) 准备独立的客户端和 MuJoCo 环境。验收使用 SDK `f730b8d`、Backend `463e112`、rosbridge `301c880`。安装 SDK 包后仍需保留场景文件。可在两个终端设置 `PYROBOT_REPOS` 指向同时包含三个原版仓库的目录。

在 ASPIRE 根目录启动本机运动学求解器。双罐场景使用下列迭代次数和阻尼。

```bash
repos="${PYROBOT_REPOS:-$PWD/third_party/机器人统一接口/repos}"
g1="$repos/pyrobotool_backend/configs/robots/agibot_g1"
PYTHONPATH="$repos/rosbridge" OPENBLAS_NUM_THREADS=1 \
  .venv-pyrobot-mujoco/bin/python -B -m kinematic_solver --backend simple \
  --host 127.0.0.1 --port 18093 --iterations 100 --lambda 0.0002 \
  --profile-path "$g1/profile.json" --urdf-path "$g1/model.urdf" \
  --left-tcp-link Link_hand_l --right-tcp-link Link_hand_r
```

另开终端，在 ASPIRE 根目录先验证固定工位参考策略。若更换端口，在命令中指定 `--solver-port`，集成测试用 `G1_SOLVER_PORT`。参考策略仅用于场景回归和准备姿态，不传给 Agent。

```bash
repos="${PYROBOT_REPOS:-$PWD/third_party/机器人统一接口/repos}"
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
