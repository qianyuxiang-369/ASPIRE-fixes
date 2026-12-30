# P9.1　原生能力对齐审计与改造边界

审计时点为 2026-12-30 UTC。下表行号均指改造前的固定版本。实际改动与验收按编号在收尾清单回填，避免把计划当成结果。

| 参照物 | 固定身份与可复查材料 |
| --- | --- |
| 原生代码 | 本地 `upstream/main@fa00f0ef2bc1d91d594b9aa502c22133c9f538f7`，git archive 后再读，逐文件 `audit/upstream.sha256`。未拉取远端 |
| 本地开发线 | `feat/pyrobot@a813d2de3507c2996f4f9945eb470c1637d3aa72` 加尚未提交的 P7 和 P8，实际比较对象为 `outputs/pyrobot-p8/g1-v1/p8-study/ASPIRE.tar.gz`，不能用 HEAD 替代。P8 继续用独立冻结副本 |
| 真实原生调用 | `outputs/runs/2026-12-03_09-48-08_groupA-coldstart` 的 9 份 worker 和 `2026-12-03_16-09-17_groupB-curriculum` 的 10 份。只统计找到的记录，先前单独完成的任务不补计 |
| 真实托管调用 | P8.6 五组 30 位作者，33 份实发输入含恢复。以 JSONL 内完成的工具回复为准，服务器记录与模型可见回复分别核对 |
| 证据索引 | `outputs/pyrobot-p9/alignment/audit/{inputs.py,inputs.log,native-workers.csv,native-verification.csv,pyrobot-workers.csv}`。按原始路径、行号、SHA 复查。历史运行使用当时的运行参数和提交，不假设和当前模板逐字相同 |

以下 `H` 代表 `src/cap_harness`，`Y` 代表 `H/pyrobot`，`I` 代表 `.claude/skills/iterative-debugging`，`F` 代表 `I/scripts`，`E` 代表 `experiments/pyrobot`。原生 main-agent 618 行、subagent 570 行、verifier 219 行，本地 subagent 586 行、verifier 223 行。用户所说的 586 行指本地版本。5 份经验文件（636 行）在两版之间哈希全部相同。

## 从自然语言到一次动作，信息来自哪里

LIBERO-Pro 的一次实际例子可查 A 组 `worker_task_0.log` 第 19、608、773、938、1093 行，以及 `libero-pro/libero_goal_swap/task_0/debug/explore/0051/run-20261203T102002.125571Z-6ac20c2e/trace/calls/call-000001-get-task-context/output.json`。注册表和运行器决定 suite、task_id，适配器从任务元数据取 `Open the middle layer of the drawer`。`get_task_context()` 还返回任务名、族和步数（1000、已用 0）。机器人、相机、工具和经验各有其他来源。不能把它描述为在一个函数中理解任意用户输入、加载模型并自动注入所有经验。

该日志第 1331、1562、1746、1942、2051 行分别返回探索、定位、抓取、搬运和操作文档。19/19 找到实际 Prompt、任务上下文和关键帧/视图命令，19/19 返回探索、抓取、定位和操作经验，18/19 返回搬运经验。6/19 找到录像或 FFmpeg 命令，16/19 有 steps 轨迹，17/19 有 program-result 线索。命令痕迹不等于理解。历史 A 组的 `run_groupA_lane.sh:36–72` 也改过参数，使用的 DeepSeek 路线与本轮指定 Pyromind 不等价。

| 编号 | 原生实现 | 实际托管路径、原因及判断 | 最小措施和验收 |
| --- | --- | --- | --- |
| 01 任务 | `H/contracts.py:424` TaskContext，`H/api.py:172`，`H/run.py:143,304,322` | 本地 `H/run.py:105` 提前进入独立仿真。`Y/tasks.py` 4 个注册任务，`Y/fix.py:82,138` 精确键或整个公开文本直接匹配，其余由结构化模型匹配。路由和原文、公开约束、标定混装易误读 | 保留标准入口和注册表，分层组装。中文、英文、冲突、歧义、预算恢复都用实际输入测，拒绝时不启动作者 |
| 02 机器人 | `H/libero/adapter.py:459,631`，`robosuite/adapter.py:220,367`，`behavior/adapter.py:646,792,1352`，`yam_real/adapter.py:315,450` 均使用各自任务和设备来源 | PyRobot 按 SDK 发现能力。真实 YAM 外参、Panda 指宽和特定 benchmark 的控制器不适合 G1。`Y/tasks.py` 混入一处针对物体的抓取姿态提示 | 分离标定来源，验证 SDK 能力和姿态、掌心定义；不移植专用控制指令 |
| 03 组装 | `I/main-agent-prompt.md:226,266,295,313,414,553` 与 `F/dispatch.py:117,260–308` | `dispatch.py:314–369` 先组装再由 managed 分支整体替换。非托管 `pyrobot-sim.md` 的文件路径提示和补充接口说明不能证明托管作者看到。最终只有 `pyrobot-worker.md` 25 行、`skills/pyrobot.md` 5 行与参数。33 份实际输入印证 | 共享可迁移段，保留紧凑隔离协议，检查实发内容。不能把 586 行原样注入 |
| 04 经验 | `I/skills/{task-exploration,localize,grasp,transport,manipulation}.md` | 5 份文件未丢失，作者无 shell，原生命令式读取路径不可用。遮挡、标定、撤手、持物保护、恢复等知识随之缺失 | 共享经验入口，校验可获得性、调用与引用三层，禁用特定机器人数值和特定题目答案 |
| 05 发现 | `H/api.py:151,205,227,256,295,306,398,502` 以及 `I/subagent-prompt.md:94–177` | `Y/extensions.py:50`、`Y/native.py`、`F/pyrobot_worker.py:220` 复用算法、SDK 反射；授权、注册、说明到达、实际调用相互独立。长返回和计算额度容易误读 | 目录、按需详情与预算来自同一元数据。用实发回复核验，允许不用昂贵工具 |
| 06 规划 | `H/contracts.py:979` MotionStrategy、`H/api.py:502,684` 和 subagent 的 PyRoki / cuRobo 选择规则 | PyRobot 的 SDK 插值、离线多段 IK、G1 GPU 碰撞规划是不同语义。不能给 SDK 虚构 PyRoki 或原生双臂同步能力。原先缺少选择及失败指导 | 把接触、空载、持物和规划的证明边界说清楚。核对工具实参和结果，不强制使用 |
| 07 探索 | `I/subagent-prompt.md:231` 及真实任务上下文、探索日志 | `F/pyrobot_worker.py:220,267,317` 初始相机、限量离线检查和只读试探合理。74 次 observe、82 次 probe 有完成回复，无任意文件和设备访问 | 保持隔离与试探额度，传原始任务、公开上下文及可用传感器，校验无评测身份 |
| 08 生成与执行 | `I/subagent-prompt.md:264`，`H/run.py`、`H/batch.py` | `Y/fix.py:26` 真实独立 CLI，`F/pyrobot_worker.py:70,146,345` 复用原生批跑和记录，`Y/sdk_policy.py` 的 AST、参数预检保护同进程并节省无效批次。199 次 submit 完成回复，202 次已执行开发扫测，恢复时存在已写盘未回包 | 保留预检和版本哈希，测试中断不重算、完整开发集与单场一致 |
| 09 过程证据 | `I/subagent-prompt.md:275` 的 outcome、program、trace、keyframe、overlay、video 分层排查 | `F/pyrobot_worker.py:169,366,386` 保存的录像比对话可用信息更丰富。180 次成功 inspect_trial 回复全部无图，初始图和主动采集无法替代异常时刻 | 原有时间轴按需提取少数帧及叠图，明确时间精度、原因不确定性。复查历史失败与实际模型判读 |
| 10 修订 | `I/subagent-prompt.md:275,326` 最大失败簇、每模式三版、回归 | `submit` 约束统一大小写后的同名模式，改写名称可能绕过。`E/feedback.py:83,102,118` 保留局部进展，但相关退化靠手工比较 | 比较同一开发条件下的状态变化，保留原始判分和证据，检测别名与假改进 |
| 11 选版 | `I/subagent-prompt.md:359` 成功数、程序成功数、简单度 | PyRobot 增加同分风险与阶段证据、AST 和摘要。程序成功不能证明任务完成。使用 evidence 细分零分是已有改进 | 固定同一排序，不访问盲测选版，分离研究归档与验证资格 |
| 12 来源审查 | 原生同段 PASS/QUARANTINE，禁止真值和固定场景尺寸 | `finish` 文本自审，`assess:445` 独立评分。A3r1 使用开发测量的 32 mm，事后标记晚于选版。禁止 shell 并不能约束记忆的尺寸 | 封存前记录来源、未审或有疑点隔离，审计命中需上下文，禁止靠数字黑名单裁决 |
| 13 独立集 | `I/subagent-prompt.md:372` 单次独立复验，`F/campaign.py` | `Y/fix.py:116` 预先确定盲测，`assess` 在作者退出后执行，含历史、首版与布局额外研究。原生非特权原则保留 | 记录盲集承诺和已选 SHA。不得用历史和盲测信息重新修改策略 |
| 14 经验评价 | `I/subagent-prompt.md:431–537`、`F/campaign.py:60,98,115,177,389` | `F/pyrobot_worker.py:401` 仅 useful / not-applicable。30/30 的 not-applicable 与真实 finish 入参一致，非系统默认值。只有 `pyrobot.md` 可评，D3r2 等明确认为没有可用经验。两种提案数组由代码直接置空，不代表作者没有想法 | 恢复负面评价、证据与可选提案，实际检验入参和报告。原生 19 份中分别 17 份有新增和编辑 |
| 15 验证与晋升 | `F/dispatch.py:133`、`I/verifier-prompt.md:48–89`、`I/main-agent-prompt.md:414` | 原生 staging、lint、独立目录、至多两次尝试、51–55 五个种子至少 4/5。B 组 7 份报告 6 verified、1 refuted。托管路径没有运行这段，不应把一次实验通过视为经验通过 | 隔离候选、作者和验证者，保留独立标准，禁止在对照阶段共享新经验 |
| 16 EvoSearch | `.claude/skills/evosearch`、`evosearch_eval.py:108–132` 按既有结果复用 | 当前是单作者 Fix Loop，未运行并行种群变异。增加搜索会改变作者数量、预算和问题 | 保留原路径、兼容性回归，无证据支持改为种群搜索 |
| 17 冻结与部署 | 原生 run/批跑与产物约定，机型执行由适配器决定 | `E/deployment.py:90,143,206,230` 和 SDK 能力、依赖、标定、字节检测为迁移所需。真实灵巧手、校准、连续轨迹等不能仅凭仿真断言 | 仿真独立无 LLM 回放，分开报告算法依赖、模拟器和真机。禁止探测设备 |

## 易混淆的任务提示

`scripts/pyrobot_swap/evaluate_swap.py:75` 定义左掌参考点 `(0,0.05,0.102) m`。属于模型物理参数，可独立声明来源。`local X along the can axis` 将工具与待抓对象绑定，约束没有指定该姿态。`Y/planning.py:27` 的候选生成约定不能反推成任务要求。仅在可查证时描述手的局部方向。公开成功条件中的使用左手、升高量、容差、稳定时间、右臂和非目标保护仍保留。33 份输入都包含旧短语。不能凭观察到使用竖直轴就断言该提示造成结果。

## 最小改造次序

1. 在并行副本保留完全原始快照。P9.2 只做各组共同的任务信息去提示、协议隔离和模型接通。其余仍使用原有托管输入、工具、访问方式。P8 E 不作同协议 A。任何新发现的执行差异都须在消融前处理。
2. P9.3 让公开任务、机器人标定、实时观测、能力说明、共享经验和修订协议可分别检查。P9.4 增加开发后证据读取。P9.5 保持原生调度，补回退、比较和来源审查。独立评测信息不进入运行策略或作者。
3. P9.6 将工具说明变化与指导加证据变化交叉，统一算法、工况和选版。P9.7 使用非同一操作目标核验用户入口，P9.8 仅在隔离目录验证提案。补丁、报告、密钥和实验数据各自分离。

复用的关键边界是调度和算法。P8 的 `pyrobot-fix` 确实走原生 campaign、dispatch、batch 和评测基础设施，但任务作者的输入、经验和证据是专用实现。此处是偏离最明显、可优先修复的地方。不得将原生工具说明直接当作已授权的 SDK 命令，也不能以隔离为由省略通用经验。

## 补查

- 原始 SDK 的 `examples/G1-swap/hand.py:1` 独立给出三个轴的物理定义。用它替代针对物体的指向要求，保留左手耦合语义和掌心参考点，见[基线](baseline.md)。
- 运行 `audit/privacy.py p8`。33 份实发 Prompt 和 567 份工具回复（含失败）中未匹配实验目录、工况身份、仿真对象坐标键、私有工具或显式种子编号。字段扫描不能证明所有数字的来源合法，也不推断模型一定读到了整段文字。
- `audit/budgets.py p8` 未发现 30 位作者在 202 个版本中提交语法树完全相同的程序，或同一模式超过三版。统一大小写、标点与空格后统计也成立。即便用 15 个开发工况的程序结果、阶段、失败码和接触信号替代作者命名，也未发现同一前序证据被修订四次。记录没有证明作者在规避限制。实现仍须预防简单改名，不应强行把不同根因合成一个类别。
- 真实路由先测中文交换、二选一、相反手臂、额外落地目标、相机坐标及超精度约束。Terra 匹配 6/6，见 `audit/original-route`。只调用同一意图匹配模块，未为这些测试启动新实验。
