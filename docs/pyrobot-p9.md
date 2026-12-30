# 用自然语言启动 PyRobot 仿真

## 用户怎么运行

在已经配置好 [PyRobot 环境、算法服务和 Codex 登录](pyrobot-p8.md)的 ASPIRE 根目录，选择一条命令。每次运行均会启动一个独立的仿真研究，可能调用模型多轮、试跑许多次并保存录像。

```bash
.venv-pyrobot/bin/cap-harness pyrobot-fix '找到红罐和黑罐的三维位置。'
.venv-pyrobot/bin/cap-harness pyrobot-fix '把红罐拿起来再放回原处。'
.venv-pyrobot/bin/cap-harness pyrobot-fix '交换红罐和黑罐的位置。'
```

当前目录只有 `locate`、`lift`、`transfer` 和 `swap` 四个任务。还可以请求「将红罐移到柜顶中心沿基座正 Y 方向偏移 19 厘米处」。可以使用中英文或不同措辞。输入登记名或完整公开契约时直接匹配，其他输入由同一模型做结构化意图匹配。只在能唯一匹配且没有显式冲突时才应该执行。提到「拿一下」「放旁边」可能缺少目标，另一只手、方向相反、附加动作、更严的精度要求等可能和当前评分器冲突。换一个任务需要提供有依据的公开约束、可执行环境和独立评分，入口不会自行发明这些东西。

`Fix Loop:` 后显示结果目录。路由结果写入 `tasks.json`，原始自然语言保留在 `language`，系统补充的目标与标准在 `metadata`。先看匹配是否符合本意。结构化路由仍可能误判。拒绝后不会为该输入启动开发仿真。该入口只面向本机仿真，不能用于远程设备。

## 谁决定了什么

| 内容 | 来源和边界 |
| --- | --- |
| 用户想做的事 | 命令行原话。模型只从注册任务中匹配，不改写原文 |
| 评分和约束 | [任务注册与公开上下文](../src/cap_harness/pyrobot/tasks.py) 用原生 `TaskContext` 提供基准目标、精度、稳定性、禁止动作等 |
| 机械臂与末端 | 初次 `observe` 查询本场 SDK 的能力和状态。缺少的手掌参考点、坐标轴和开合约定见[带来源的模型标定](../scripts/pyrobot_swap/hand.json)，仅适用简化左手 |
| 观测 | SDK 的相机视图、有效深度、位姿和内参随场景获取。初次探索展示一个开发工况，执行中的策略需采集本次观测 |
| 工具及操作经验 | [工具目录和共享摘录](../src/cap_harness/pyrobot/guidance.py)按真实启用项给出索引。经验和诊断是待验证的建议，无指定抓取姿态或必选算法 |
| 生成和修订 | [原生调度](../.claude/skills/iterative-debugging/scripts/dispatch.py)、[作者约定](../.claude/skills/iterative-debugging/pyrobot-worker.md)和[托管工具](../.claude/skills/iterative-debugging/scripts/pyrobot_worker.py)共同限制权限、版本与反馈 |
| 私有评分 | 仿真碰撞、物体状态和工况编号由评测器使用。开发完成后只反馈相对事件和所选证据，不给策略提供仿真坐标。独立集成绩不发回作者 |

## 作者实际能用什么

- `observe` 展示初始能力、图像与提交额度。也可按字段取回。`snapshot` 保留 SDK 的原始能力和会话的 `motion_enabled`。写策略时以 `api.methods` 为准，只读会话不会列出运动方法。提交前也按同一名单检查。`describe` 解释已启用的能力，保留真实签名、用量限制和替代方案。`probe` 是有限次只读试探，不能调用 `stop`。
- `submit` 先做语言边界、参数与返回预检。获准的每个版本在同一开发集运行，修订会列出解决和新增的失败。`inspect_trial` 查看具体一场。使用增强反馈时，`check_path` 可以在提交前诊断目标是否存在运动学困难。它无法证明路径安全。
- 默认完整指导且启用增强反馈时，`review_evidence` 从开发录像截取动作、事件或时间附近的画面，对已保存的分割结果提供可视化。画面只能说明拍到的情况。要判断物体是否保持住，仍需和动作时间、接触及位移证据对照。
- 作者用 `finish` 说明选定策略的测量来源并评价经验。未独立核实的经验保留为提案。上述开发工具不会出现在冻结程序里。运行时合法输入仍来自 SDK 与可选算法。

## 一次性实验配置

使用 `pyrobot-fix` 的独立终端。`ASPIRE_PYROBOT_GUIDANCE` 默认 `full`，提供新版能力目录和开发指导。研究消融用 `tools` 只改工具说明，用 `practice` 只改经验和证据访问。旧 A 组在[独立基线](../reports/pyrobot/g1-swap/p9/protocol.md)上运行。设置指导方式不自动启动 SAM3、Contact-GraspNet、cuRobo 或授权额外控制能力。算法开关与模型版本按[服务说明](pyrobot-p8.md#选择算法与服务)配置。若只需增强反馈，在实验终端设置 `export ASPIRE_PYROBOT_FEEDBACK=1`。

默认请求 `gpt-6.1-terra`，可用 `--model gpt-6.3-astra`。使用 `--model deepseek/deepseek-flash` 时由操作者在隔离进程的环境变量 `PYROBOT_MODEL_KEY` 提供 Pyromind 凭据。服务限定为原有 Pyromind Responses 端点。不要把密钥放进命令、脚本、记录或版本库。所有模型请求 high，网关返回的实际推理档位和用量可能缺失。

## 核验与复现

默认至多八个程序版本。独立工况的抽样清单在作者启动前封存。研究时用 `--output-root` 明确指定每次的结果目录。中断时保留同一输出目录和完全相同的设置，等遗留子进程结束后再续跑。更换任务、能力、预算或代码版本时另起目录。[原始记录、复播和分区说明](pyrobot-p8.md#读取结果续跑与独立回放)给出具体命令。

1. 查看 `author/*.prompt` 和 `*.jsonl`，确认实际输入与工具回执。工具出现在目录里、作者查询说明、策略编写了调用、运行时实际执行以及最终任务通过分别计量。
2. 查看 `campaign/pyrobot-sim/g1_swap/task_*/` 的 `development.json`、`code/CHANGELOG.md`、`findings.md`、`skill_report.json` 和 `selection.json`。失败时也可能保存 `fix_code.py`，便于定位和复现。
3. 在 `assessment.json` 分开看首版和选版盲测、程序完成、独立达标与碰撞标记。四个分区都至少通过一次、没有记录到柜体或自接触风险、来源声明为真才生成仿真候选包。声明为真仍需审查。机器人的手部模型、执行接口、算法依赖、观测和环境标定等必须另行验证。即使存在 `frozen/` 也不能据此认定可上真机。

## 可选的经验验证

若 `skill_report.json` 确有候选，在作者结束之后单独审查。下列 `study` 指向一次 `pyrobot-fix` 的结果目录，工具与库应匹配该实验。先生成公开材料，不调用模型。

```bash
script=.claude/skills/iterative-debugging/scripts/pyrobot_verify.py
.venv-pyrobot/bin/python -IB "$script" "$study"
```

检查打印的 `review.md` 全文。确认没有完整解法、作者私有记录、盲测反馈或针对题目的参数，且提案确实值得独立复验。仅在完成这一步后，将打印的摘要作为 `digest` 传入。

```bash
.venv-pyrobot/bin/python -IB "$script" "$study" --reviewed "$digest"
```

复验默认用全新 Terra 会话和前五个开发工况，至多提交两个完整版本，任一版通过四场则提前结束。它不使用历史、独立复查或盲测工况。独立指新作者，仍属同任务。另见[验证说明](../reports/pyrobot/g1-swap/p9/verification.md)。`campaign/verification/*/verification_report.json` 中 `verdict` 描述复现成绩，`proposals[].disposition` 判断每条建议的依据。两者要分开看。脚本不会将候选写入共享库。

最终结果与适用范围见[原生能力核验记录](../reports/pyrobot/g1-swap/p9/README.md)。
