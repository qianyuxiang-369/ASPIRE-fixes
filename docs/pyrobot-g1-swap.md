# G1-swap 仿真实验

SDK 示例对应本地分支 `feat/g1-swap-sdk-backend` 的提交 `615bd59`。客户端沿用 `f730b8d`，Backend 和 rosbridge 分别为 `463e112`、`301c880`。ASPIRE 客户端运行在 `.venv-pyrobot`，仿真及评测使用 [原有 MuJoCo 环境](pyrobot.md)。脚本只向自己在本机创建的临时服务提交策略。每次运行重建场景，进程间不保留变量或数组引用。

先按 SDK 仓库 `examples/G1-swap/README.md` 启动本机求解器，使用 100 次迭代和 0.0002 阻尼。另开终端从 ASPIRE 根目录运行。以下命令使用默认求解器端口 18093，其他端口可通过 `--solver-port` 指定。

```bash
repos="$PWD/third_party/机器人统一接口/repos"
b="$repos/pyrobotool_backend"
scene="$repos/pyrobot-sdk/examples/G1-swap"
export PYTHONPATH="$b:$b/src:$b/third_party:$scene" MUJOCO_GL=egl
sim=.venv-pyrobot-mujoco/bin/python
runner=scripts/pyrobot_g1_swap.py
mkdir -p outputs
out="$(mktemp -d -p outputs g1-swap-XXXXXXXX)"
"$sim" "$scene/evaluate_swap.py" --task swap
```

在线组将自然语言目标写入 `goal.txt`，允许逐段决策。开发组使用另一份 `dev.txt`，要求每轮仅提交一段自包含策略。启动器使用本机 Codex 登录和 GPT-6 Luna，会消耗模型额度。任务中须说明仅授权本机仿真，限制使用 CAP 的能力图和策略执行工具。每次指定新的输出目录。

```bash
"$sim" "$runner" --task transfer --ready --prompt goal.txt --out "$out/online"
"$sim" "$runner" --task transfer --ready --prompt dev.txt --out "$out/dev1"
"$sim" "$runner" --task transfer --ready --prompt dev.txt --previous "$out/dev1" --out "$out/dev2"
```

`--previous` 要求上一轮已生成 `score.json` 且只提交过一段策略。它只提取该段程序及 SDK 成功或错误回执。检查策略、调用和结果后，可选择一份原文冻结。下面的回放由 ASPIRE 在新 SDK 会话中执行，无需模型调用。

```bash
cp "$out"/dev2/run/*/policies/*.py "$out/frozen.py"
"$sim" "$runner" --task transfer --ready --policy "$out/frozen.py" --out "$out/replay" --video
```

- 默认从场景原始姿态开始。`--ready` 由评测侧先执行三次 SDK 运动，使张开的左手停在红罐正上方约 15.5 cm。评分、录像和客户端计时从准备完成后开始。不同起点应分组报告。
- `execution.json` 记录客户端墙钟耗时，离线另有程序哈希和执行结果。`score.json` 按物体接触、位姿和稳定性独立判分。程序成功、Agent 的自述、任务达标是三种独立证据。应分别检查，进程退出码只表示试验脚本是否运行完毕。
- `run/*/` 下保留事件、程序、图像和数组。在线执行另有输入、Agent 日志和回答。主机记录的 `states.jsonl` 用于 V1 离线渲染，`--video` 生成 `videos/overview.mp4`，须安装 imageio 和 ffmpeg 插件。录像按仿真时间播放，省略模型思考等待。
- 场景不提供工位评分工具。已知坐标和准备姿态属于明确提供的实验条件，不能据此宣称视觉定位、真机可迁移或动态场景泛化。控制和评测限制见 SDK 示例说明。
