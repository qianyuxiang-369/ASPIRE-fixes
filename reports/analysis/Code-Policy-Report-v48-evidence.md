# Code Policy 阶段汇报 · 证据索引

配合[五页报告](Code-Policy-Report-v48.pdf)使用。以下相对链接指向当前工作区，部分仿真日志未纳入版本控制。本次依据既有运行记录复核，未重新调用模型或启动仿真。

## 第 1–2 页　方法和架构

- [OpenVLA](https://arxiv.org/abs/2406.09246) 与 [Code as Policies](https://arxiv.org/abs/2209.07753) 说明动作预测和程序生成两种路径。[π0 论文](https://arxiv.org/abs/2410.24164)报告了叠衣服等操作；[ContinualVLA](https://arxiv.org/abs/2605.26820) 报告真机顺序微调 π0.5 后旧任务均分从 86.9 降至 31.4；[COAP](https://arxiv.org/abs/2610.12369) 报告离线构建共享代码库在跨任务中复用率达 83%，在线冻结执行单步约 0.3 ms。补充示范和微调是可选的适配方式。叠衣服是说明动作复杂性的例子，不能据此判断哪种方法更擅长某一整类任务。固定工位是优先研究的场景假设，投入项是定性分析，未做同预算 VLA 对照，也未在真实产线验证。
- [论文首页](../../ASPIRE.pdf#page=1)列出 NVIDIA、密歇根大学、伊利诺伊大学厄巴纳-香槟分校、加州大学伯克利分校和卡内基梅隆大学。[arXiv 提交记录](https://arxiv.org/abs/2607.00272)显示初稿提交于 2026 年 6 月 30 日，第二版提交于 10 月 20 日。[项目发布记录](../../README.md#L13)将 ASPIRE v1.0 标在 2026 年 10 月。系统定位参见 [NVIDIA 项目主页](https://research.nvidia.com/labs/gear/aspire/)。
- [ASPIRE 论文 §2](../../ASPIRE.pdf#page=4)描述 Actor 调试和演化搜索。[独立验证与入库](../../ASPIRE.pdf#page=6)还包括协调者检查接口合规性。[表 5–7](../../ASPIRE.pdf#page=25)给出三套基准结果。LIBERO-Pro 的 72% 对应三组各两类扰动共 60 个任务配置。[项目完整套件](../../docs/libero-pro.md#L35)再计入 Long 共 80 个配置。
- [架构矢量图](Code-Policy-architecture-v10.svg)按功能分层。左侧 02–05 表示本地冻结程序执行路径，依然调用感知和规划工具。右侧的经验复用依赖离线验证，换机器人后还须重验技能的适用条件。
- 移盘子示例来自[最终程序](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/evosearch_task5/libero-pro/libero_goal_swap/task_5/evosearch_best_code.py#L137)和[留出种子 1 关键帧](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/stage4_50seed/groupB/task_5/libero-pro/libero_goal_swap/task_5/runs/1002bae7cd7e51f9/results/0001/run-20261205T091953.915889Z-964a1530/media/keyframes)。第 1 页以 LIBERO-Pro 为例说明离线调试和冻结评测。移盘子程序每次根据当前画面的识别结果计算抓点和放置位置。第 196 行起，重试后仍未检测到持物时会采用预设偏移量继续规划。检测结果用于触发重试，并非搬运的硬性前提。程序第 140–156 行用 find_held 检查盘子，未检测到时松爪、重新定位并再次抓取。调用经过[运动接口](../../src/cap_harness/api.py#L1368)及[轨迹执行适配](../../src/cap_harness/libero/adapter.py#L738)。

## 第 3 页　Quick Start 数据与成本

### 哪些设置来自论文、项目和本地实验

- **论文**　[图 4a](../../ASPIRE.pdf#page=9)列出 LIBERO-Pro 开发用种子 51–65、最终评测用 1–50。[表 10](../../ASPIRE.pdf#page=30)明确用 66–80 在迭代调试和搜索结果间选版。[表 14](../../ASPIRE.pdf#page=33)中的 Goal / Position perturbation 与本次任务范围对应。这组任务保留原始指令，改变可移动物体的初始摆放，区别于修改指令的任务扰动。
- **项目**　[Quick Start](../../README.md#L83)指定 libero_goal_swap 全部 10 题。[调试流程默认划分](../../.claude/skills/iterative-debugging/main-agent-prompt.md#L29)与[执行模板](../../.claude/skills/iterative-debugging/subagent-prompt.md#L199)给出三组种子。调试流程使用 seeded，根据种子采样起始位置。[底层命令单独运行](../../docs/libero-pro.md#L69)的默认值是 saved，使用有限的预存状态。两者有区别。
- **本地设计**　模型为 deepseek-flash。A 组每题回到相同的初始技能库，不带入前题新经验。B 组按 7、0、2、4、6、8、9、3、5、1 顺序做题，累积通过验证的技能。用本轮结束时的技能库重跑任务 4 和 6，对任务 5 单独搜索。见[实际种子配置](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/campaign.json)、[技能入库和做题顺序](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/groupB_summary.log)及[重跑记录](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/groupB_stage3_rerun.log)。
- **如何理解每题 15、15、50**　每题开发用的 15 个种子可反复运行多个程序版本，检查用的 15 个种子用于比较并选择方案。重跑和演化搜索后重复使用过检查集。每题冻结一个最终程序，在没有参与调试和选版的 50 个种子上各测一次。A、B 两组各完成 10 题、500 局留出评测。不同种子未必对应完全不同的布局。

### 已有基准验证了什么

10 道题各自冻结一份程序，复用范围是同一任务的不同初始位置。A 组在编号 2、4、6、7、8、9 六题达到 50/50。B 组在编号 1 和 5 分别多成功 47 和 45 局，这两题的差距占净增 104 局中的 92 局。抓放经验复用和多候选搜索均有记录，试验未将其单独设为控制变量。执行阶段无需编程模型，仍要运行感知、规划和仿真。没有测量总成本的回收周期。

### 逐题结果与分母

[本地方案](../libero-pro/2026-12-06_v1.0_libero_goal_swap_deepseek-flash.md)与[评测脚本](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/stage4_50seed/run_stage4_50seed.sh#L25)记录首批设置。两批均使用 seeded 初始化、相同的 1–50 号种子和每局 1,000 步上限。[完整逐题统计](LIBERO-Quick-Start-results-v26.csv)含两组成绩、批次用时、模型用量、框架提交和 20 份评测清单的路径。

| 编号与任务 | A 首轮检查 | B 首轮检查 | B 重调与搜索后检查 | A 留出 | B 留出 | B 估算元/题 |
|---|---:|---:|---:|---:|---:|---:|
| 0 · 打开柜子中间抽屉 | 13/15 | 15/15 | 15/15 | 46/50 | 50/50 | 4.79 |
| 1 · 把碗放到炉灶上 | 1/15 | 15/15 | 15/15 | 1/50 | 48/50 | 0.71 |
| 2 · 把酒瓶放到柜顶 | 15/15 | 15/15 | 15/15 | 50/50 | 50/50 | 1.20 |
| 3 · 打开顶层抽屉并放入碗 | 10/15 | 15/15 | 15/15 | 31/50 | 48/50 | 6.15 |
| 4 · 把碗放到柜顶 | 15/15 | 10/15 | 15/15 | 50/50 | 49/50 | 2.47 |
| 5 · 把盘子移到炉灶前 | 0/15 | 0/15 | 14/15 | 0/50 | 45/50 | 11.18 |
| 6 · 把奶油奶酪放入碗中 | 15/15 | 11/15 | 15/15 | 50/50 | 50/50 | 3.63 |
| 7 · 打开炉灶开关 | 15/15 | 15/15 | 15/15 | 50/50 | 50/50 | 5.35 |
| 8 · 把碗放到盘子上 | 15/15 | 15/15 | 15/15 | 50/50 | 46/50 | 1.39 |
| 9 · 把酒瓶放到架子上 | 15/15 | 15/15 | 15/15 | 50/50 | 46/50 | 4.13 |
| 合计 | 114/150 | 126/150 | 149/150 | 378/500 | 482/500 | 41.00 |

首轮检查 3 题增加 21 局（开中间抽屉 +2、碗放炉灶 +14、开抽屉放碗 +5），2 题减少 9 局（碗放柜顶 −5、奶酪入碗 −4），5 题持平，其中移盘子两组都是零分。净增 12 局，即 8 个百分点。这次对照包含做题顺序和技能使用方式的差异，未单独测量技能库效果。

**B 组的 3 个数字**　首轮检查 126/150（84.0%）。按[论文 §2.4](../../ASPIRE.pdf#page=7)的后向迁移机制，用首轮结束时的技能库重调碗放柜顶和奶酪盒入碗，在原检查集分别多成功 5 局和 4 局。移盘子用 §2.3 的演化搜索后多成功 14 局。其余 7 题沿用原结果，合计 126 + 5 + 4 + 14 = 149/150（99.3%）。检查集参与选版。最终留出 482/500（96.4%）使用另一组种子，B 组未单独对首轮 10 个程序做整套留出评测。

**两组冻结后的差距**　A 组 378/500（75.6%），B 组 482/500（96.4%），相差 20.8 个百分点。B 组在 4 题共多成功 113 局（碗放炉灶 +47、移盘子 +45、开抽屉放碗 +17、开中间抽屉 +4），在 3 题共少成功 9 局（碗放柜顶 −1、碗放盘子 −4、酒瓶放架子 −4），其余 3 题相同。碗放炉灶和移盘子合计多成功 92 局，其余 8 题合计净增 12 局。B 组投入了额外调试，不能将差距单独归因于技能库。

**两批评测记录**　首批 12 月 5 日，框架提交 `4c8bea5`，B 组十题和 A 组 0、1、3、5 题使用 4 个工作进程。12 月 14 日使用 `024324f` 补齐 A 组另外六题。两次提交之间 `src/cap_harness/libero/` 无差异，共享框架有改动。补测使用原先选定的 A 组程序，两批的并行度及版本不同，不以运行时间差估计策略效率。

| A 组补测任务 | 工作进程 | 成功局数 | 评测清单 |
|---|---:|---:|---|
| 2 · 把酒瓶放到柜顶 | 4 | 50/50 | [manifest.json](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/stage4_50seed/groupA/task_2/libero-pro/libero_goal_swap/task_2/runs/5f0e37aa85484237/manifest.json) |
| 4 · 把碗放到柜顶 | 4 | 50/50 | [manifest.json](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/stage4_50seed/groupA/task_4/libero-pro/libero_goal_swap/task_4/runs/e907cc9e691c78d2/manifest.json) |
| 6 · 把奶油奶酪放入碗中 | 3 | 50/50 | [manifest.json](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/stage4_50seed/groupA/task_6/libero-pro/libero_goal_swap/task_6/runs/8d3a79a45f694f88/manifest.json) |
| 7 · 打开炉灶开关 | 3 | 50/50 | [manifest.json](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/stage4_50seed/groupA/task_7/libero-pro/libero_goal_swap/task_7/runs/13b8c2b3afc326e6/manifest.json) |
| 8 · 把碗放到盘子上 | 3 | 50/50 | [manifest.json](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/stage4_50seed/groupA/task_8/libero-pro/libero_goal_swap/task_8/runs/4198aba6bbdfd921/manifest.json) |
| 9 · 把酒瓶放到架子上 | 3 | 50/50 | [manifest.json](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/stage4_50seed/groupA/task_9/libero-pro/libero_goal_swap/task_9/runs/4c261818cec3a090/manifest.json) |

每组每题均有 50 个不重复种子。逐批核对 manifest.json 中的任务、种子、步数、程序哈希及完成状态，20 批的 batch.json 和 1,000 份 outcome.json 的 task_success 一致。按任务判分，未将进程正常退出当作任务成功。

### 失误、技能迁移和模型随机性

- **碗放柜顶**　[B 组首轮记录](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/libero-pro/libero_goal_swap/task_4/findings.md)中，开发 15/15，检查 10/15。种子 66、72、75、78、79 上夹爪闭合但碗没离开桌面。[重新调试](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/rerun_02/libero-pro/libero_goal_swap/task_4/findings.md)时把夹持点从碗沿下方 10 毫米改到 14 毫米，原检查集 15/15，最终留出 49/50。
- **奶酪盒入碗**　[B 组首轮记录](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/libero-pro/libero_goal_swap/task_6/findings.md)中，开发 12/15，检查 11/15。种子 67、72、76、77 上夹爪移动，奶酪盒仍在桌上。[重新调试](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/rerun_02/libero-pro/libero_goal_swap/task_6/findings.md)改为分段下降并加深夹取，原检查集 15/15，最终留出 50/50。
- **随机性**　[论文表 25](../../ASPIRE.pdf#page=39)报告 Opus 4.6 三次独立调试，Goal 位置扰动的整体成绩分别为 62.8%、67.4%、59.2%。这说明论文的重复运行有波动。本地两组的任务顺序、历史技能和生成程序均有差异，追加调试又改变了策略，无法单独估计模型采样的影响，也无法证明技能迁移导致退步。
- **碗放炉灶**　[A 组记录](../../outputs/runs/2026-12-03_07-43-00_deepseek-official-task1/libero-pro/libero_goal_swap/task_1/findings.md)显示搬运中打滑、碗沿被遮挡及下降受限，单改落点未成功。B 组使用了不同抓取和搬运方案。技能报告注明任务 8 的按碗心修正落点规则有用，按可达性选择两侧碗沿的另一条规则未使用。
- 复用的直接证据来自[任务 8 独立验证](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/verification/libero-pro__libero_goal_swap__task_8/verification_report.json)和[任务 1 技能使用记录](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/libero-pro/libero_goal_swap/task_1/skill_report.json)。[落点评估](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/libero-pro/libero_goal_swap/task_1/findings.md)为 v00 与 v01 同一批开发场景，用视觉估算碗心和目标中心的平均水平距离。B 组 v00 按碗沿的夹持点对准炉灶，平均偏差 4.86 厘米。v01 改为让碗心对准炉灶，平均偏差 2.01 厘米。两次调试均为 15/15。后续 v02 调整放置高度，平均偏差进一步降至 1.55 厘米。以上记录使用种子 51–65。表中 A 组 1/15 与 B 组 15/15 来自首轮检查，使用种子 66–80，组间差异还涉及抓取和搬运方案。该题首轮检查后没有追加调试。

### 演化搜索的来源与本次配置

[论文 §2.3](../../ASPIRE.pdf#page=6)和[算法 1](../../ASPIRE.pdf#page=7)提出演化搜索。每轮生成多个候选程序，在开发场景上评测，再根据表现较好的候选及其失败记录生成下一轮。搜索对象是程序，模型权重保持不变。[项目 README](../../README.md#L101)列出了演化搜索入口。[项目模板](../../.claude/skills/evosearch/main-agent-prompt.md#L8)示例每轮 8 个候选，本地每轮 4 个，实际运行 2 轮。

- 任务 5 的[第一轮](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/evosearch_task5/libero-pro/libero_goal_swap/task_5/iter_00/iter_summary.json)含原方案，4 个候选在 15 个开发种子上分别成功 0、9、3、9 局。[第二轮](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/evosearch_task5/libero-pro/libero_goal_swap/task_5/iter_01/iter_summary.json)分别成功 14、15、14、8 局。
- [搜索记录](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/evosearch_task5/libero-pro/libero_goal_swap/task_5/findings_evosearch.md)显示第二轮的 B 号候选被选中。[首轮记录](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/libero-pro/libero_goal_swap/task_5/findings.md)显示先前已经尝试夹盘沿。入选方案调整了夹持位置、目标落点和释放高度，针对较高的盘子另设分支。[检查结果](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/evosearch_task5/libero-pro/libero_goal_swap/task_5/holdout/results.jsonl)为 14/15，最终独立留出 45/50。检查集与留出集的分母不同。

### 论文对照与费用

**96.4% 的统计对象**　B 组在 10 题上各选定一个程序，每个冻结程序执行 50 局，共 482 局达到环境成功条件。生成代码时使用了模型、已验证技能和仿真反馈，留出阶段执行固定程序。A 组首批[配对脚本](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/stage4_50seed/run_stage4_50seed.sh#L41)选择了 B 组改善明显的四题，A 组成功 78/200。其余六题补测成功 300/300，合计 378/500。不能把首轮检查的 84% 与最终 96.4% 相减来估计搜索增益，也不能把最终成绩解释为一次生成的成功率。

**模型标识**　本地 LIBERO-Pro 的任务、验证、重跑及搜索日志在 model 字段中记录的别名为 deepseek-flash（provider 为 deepseek_official），经确认实际对应模型快照为 deepseek-v4.1-flash-1017（与 Tabletop S2 配置一致）。例见[任务日志](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/worker_task_1.log#L6)、[重新调试日志](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/rerun_02/worker_task_4_rerun.log#L6)及[搜索日志](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/evosearch_task5/evosearch_task_5.log#L6)。[Tabletop S2 的模型配置](../../runs/auto_tabletop_s2_dev_smoke/drive.py#L39)为 deepseek-v4.1-flash-1017，不能据此确定 LIBERO-Pro 调用时对应的具体模型快照。

**与论文对照的限制**　论文表 18 从初始空库开始迭代调试，不做演化搜索。初始空库不等于本地 A 组每题重置技能库。我们没有在相同的任务顺序、初始技能、调试用时、模型调用预算、重跑和搜索规则下比较 DeepSeek 与 Opus。数据仅支持描述各自方案在同一组题上的表现。

- [论文表 14](../../ASPIRE.pdf#page=33)的 Opus 5.5 在 Goal 位置扰动、含搜索列为 98%。下方表 18 的 99.2% 来自另一次模型对照，不能用两者相减衡量搜索效果。

[论文表 18](../../ASPIRE.pdf#page=36)采用 10 题空库起步、无演化搜索的模型对照，报告智能体时间。和主实验表 10、14 区分。我们按 B 组串行运行时间折算，剔除阶段间空档。

- [B 组首轮](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/groupB_summary.log)约 785 分钟，估算 29.61 元。最终含[补跑](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/groupB_stage3_rerun.log)及[搜索](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/evosearch_task5)，合计约 1081 分钟、41.00 元。除以 10，约 108 分钟、4.10 元。
- [留出评测](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/stage4_50seed/run_50seed.log)按 groupB 的 START 和 DONE 配对，合计 10,323 秒，平均 17.2 分钟。新版 CSV 统一列出 batch.json 的 elapsed_s，B 组合计 10,266.027 秒，未含外层脚本开销。正文沿用外层日志口径，加上调试共约 125 分钟。费用按历史调用用量估算，未核对账单，也未计 GPU、人工或新环境开发。

模型费按 CSV 中缓存命中输入、未命中输入、输出三类用量复算。历史估算采用每百万 token 分别 0.02、1、4 元，高峰时段按两倍，重试计入。按未四舍五入的逐题费用求和。

## 第 4 页（上）　跨基准源码证据与底层适配拆分

以移盘子和装配共用的 [move_to_pose 入口](../../src/cap_harness/api.py#L1368) 为例，按本地提交 024324f 的实际调用路径拆分。

| 类型 | 对应实现 | 复用范围 |
|---|---|---|
| 直接复用 | [环境协议](../../src/cap_harness/protocols.py#L145)、[程序执行器](../../src/cap_harness/runtime.py#L261)、[运行记录](../../src/cap_harness/artifacts.py#L286)、[工具注册机制](../../src/cap_harness/registry.py#L180) | 继续使用共同的接口约定、程序运行与记录机制。无需为每个环境单独实现一套执行器 |
| 修改 | [默认相机与运动配置](../../src/cap_harness/run.py#L409)、[工具内的分支](../../src/cap_harness/api.py#L1393)、[专用工具注册](../../src/cap_harness/api.py#L1657) | 调用位置和朝向的方式可以相同。S2 未显式指定策略时，默认转到专用转运实现 |
| 新增 | [转运工具](../../src/cap_harness/api.py#L1326)、[S2 运动驱动](../../src/cap_harness/tabletop_s2/drivers.py)、[十轴避障规划](../../src/cap_harness/tabletop_s2/transit_planner.py) | 在新环境中增加具体实现，可利用已有求解库和经过验证的脚本。新增不等于从零自研全部算法 |

第 4 页沿用第 2 页的分层。可复用范围包括调试流程与部分工具的调用方式。共享模块也可能因运行兼容性和工具注册发生修改。不能据此推断整套旧策略、旧技能库或所有模块原封不动就能在新基准取得同样效果。两组新增实验未完整复跑 LIBERO-Pro 的课程、技能库和搜索流程。


### 术语和代码职责

- **仿真与资产部署**描述安装依赖、验证渲染、加载模型的工作，属于本报告的工程分类。
- **环境适配器**对应官方 [EnvironmentAdapter](../../src/cap_harness/protocols.py#L145)。它规定任务重置、读取观测与状态、执行单步动作或轨迹及夹爪控制等接口。具体实现还可以负责快照和任务结果传递。判分规则由基准提供，保存快照并非协议强制要求。
- **感知与运动规划**对应[论文 §3.1](https://arxiv.org/html/2607.00272v2#S3.SS1)的感知、几何和运动规划接口。源码分别定义了 [SegmentationProvider](../../src/cap_harness/protocols.py#L34)、[IKProvider](../../src/cap_harness/protocols.py#L72) 和 [TrajectoryPlanningProvider](../../src/cap_harness/protocols.py#L88)。原语指策略能直接调用的动作，比如导航或升降。一个动作可以调用多个工具。实际目录中也可能混合多项职责。
- **程序生成与执行方式**见[论文表 7](../../ASPIRE.pdf#page=25)的 interactive block-by-block generation 与[官方 BEHAVIOR-1K 流程](https://github.com/NVlabs/ASPIRE/blob/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7/.claude/skills/iterative-debugging/behavior/SKILL.md#L1-L15)。评测阶段复用冻结的技能库，逐场景编写策略。与 LIBERO-Pro 每题冻结程序的方式不同。执行反馈指记录哪些观测、状态与错误供智能体修改程序。

### 代码改造从仿真器延伸到智能体

| 第 2 页架构 | 移动厨房与装配的改动位置 |
|---|---|
| 05 仿真环境 | [厨房部署](../../scripts/bootstrap_robocasa.sh)、[S2 部署](../../scripts/bootstrap_tabletop_s2.sh)与[启动前依赖检查](../../src/cap_harness/doctor.py#L559) |
| 04 环境适配器 | [运行入口选择适配器](../../src/cap_harness/run.py#L141)、[厨房状态恢复](../../src/cap_harness/robocasa365/adapter.py#L403)、[S2 逐步记录物理状态](../../src/cap_harness/tabletop_s2/adapter.py#L448) |
| 03 感知与控制 | [工具注册](../../src/cap_harness/api.py#L1657)、[S2 运动扩展](../../src/cap_harness/api.py#L1308)、[厨房移动控制](../../src/cap_harness/api.py#L1783) |
| 02 → 01 策略与反馈 | [抽屉策略修改](../../outputs/runs/2026-12-09_03-53-12_robocasa365-v1.2b-approach-smoke-target/robocasa365/atomic_seen/task_6/code/CHANGELOG.md)、[S2 生成程序](../../runs/auto_tabletop_s2_dev_smoke/campaign-20261211T075908558998Z/v04/v04.py)、[智能体实际收到的反馈](../../runs/auto_tabletop_s2_dev_smoke/campaign-20261211T075908558998Z/v04/prompt.json)。本次确认尺寸遗漏，未据此声称已修复 |

### 论文中的统一接口如何落到三个基准

[论文 §3.1](https://arxiv.org/html/2607.00272v2#S3.SS1)说明三个仿真基准向智能体提供统一的感知、几何和规划接口。[§5 的预定义机器人接口限制](https://arxiv.org/html/2607.00272v2#S5)指出，工具未覆盖的能力只能由智能体用已有动作近似实现，或由人扩展接口。下列实现来自 [ASPIRE v1.0 发布提交](https://github.com/NVlabs/ASPIRE/tree/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7/src/cap_harness)，行数由本地统计。

| 基准 | 源码证据 |
|---|---|
| LIBERO-Pro | [终点收敛补发](https://github.com/NVlabs/ASPIRE/blob/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7/src/cap_harness/libero/adapter.py#L831-L865)、[夹爪接触停滞检测](https://github.com/NVlabs/ASPIRE/blob/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7/src/cap_harness/libero/adapter.py#L1076-L1094)及[初始化场景](https://github.com/NVlabs/ASPIRE/blob/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7/src/cap_harness/libero/adapter.py#L415-L455)区分按种子重新摆放物体和读取保存状态。[动作编码](https://github.com/NVlabs/ASPIRE/blob/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7/src/cap_harness/libero/codec.py#L14)把单臂目标换算成控制器需要的增量。 |
| Robosuite | [双臂坐标变换](https://github.com/NVlabs/ASPIRE/blob/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7/src/cap_harness/robosuite/adapter.py#L289-L295)对齐两臂基座。[轨迹执行](https://github.com/NVlabs/ASPIRE/blob/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7/src/cap_harness/robosuite/adapter.py#L475-L510)检查同步轨迹是否覆盖两臂，[动作编码](https://github.com/NVlabs/ASPIRE/blob/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7/src/cap_harness/robosuite/codec.py#L53-L89)把两臂动作合并到同一个仿真步。 |
| BEHAVIOR-1K | [导航失败绕障恢复](https://github.com/NVlabs/ASPIRE/blob/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7/src/cap_harness/behavior/adapter.py#L1493-L1560)、[5 类移动技能模板](https://github.com/NVlabs/ASPIRE/blob/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7/.claude/skills/iterative-debugging/behavior/skills/README.md)及[规划模块](https://github.com/NVlabs/ASPIRE/blob/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7/src/cap_harness/behavior/planning.py#L1-L8)解释共享服务缺少 R1 Pro 模型，作者对接了 OmniGibson 内的 cuRobo，并转换坐标、返回 30 Hz 轨迹。814 行含接入逻辑，不能算作从零实现规划算法。[扩展接口表](https://github.com/NVlabs/ASPIRE/blob/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7/src/cap_harness/registry.py#L59-L72)列出 9 项，含导航、躯干控制、站位选择及 2 项元数据查询。 |

### 接口、策略与实际完成的动作

- [论文表 5–7](../../ASPIRE.pdf#page=25)使用 Opus 4.6。LIBERO-Pro 的 Goal 位置扰动为 81%，三个套件两类扰动总平均为 72%。第 3 页成本表引用的是表 18 的另一组实验，其 55.6% 为不使用演化搜索的模型对照，无法直接用三组分数估算单一因素的增益。
- Robosuite 同一个模型在抓方块和螺母装配上的成功率是 97% 和 9%。[表 17](../../ASPIRE.pdf#page=35)中 Opus 5.5 的螺母装配达到 100%。9% 只反映对应模型和实验流程下的成绩。底层工具、上层策略和调试预算都可能影响结果。
- [论文图 2](../../ASPIRE.pdf#page=4)的收音机案例中，桌边的多个目标站位落在避障范围内。程序改从不同方向接近，找到可行站位后重新定位并抓取。论文表 7 的 BEHAVIOR-1K 使用交互式分块生成，每题 25 个留出种子，饮料罐和收音机的任务成功率均为 88%。不能将其视为 LIBERO-Pro 冻结执行的同一流程，也不能推断论文中的拾取无需避障。
- [厨房案例](../robocasa365/2026-12-10_mobile-manipulation_boundary.md)与收音机案例对照的是最后一个可完成的动作。前者即使能导航到柜前，也未必找到手臂够得到的站位。两例没有统一机器人、场景、模型或预算，不能据此比较基准难度或适配质量。

### 行数与改动范围

| 版本 | LIBERO | Robosuite | BEHAVIOR | 三包合计 | RoboCasa365 | Tabletop S2 |
|---|---:|---:|---:|---:|---:|---:|
| 发布版 fa00f0e | 1,899 | 1,202 | 3,211 | 6,312 | — | — |

补充源码体量核查（`fa00f0e` 快照）：`src/cap_harness/` 顶层核心 14 个文件共 8,801 行；`protocols.py` 中 `EnvironmentAdapter` 定义 10 个方法，`registry.py` 定义 24 个 `SHARED_PUBLIC_TOOL_NAMES`；3 个仿真适配包合计 6,312 行（约为顶层核心的 71.7%），真机 `yam_real/` 独立 31 个文件共 6,389 行。
| 本地 024324f | 1,906 | 1,212 | 3,223 | 6,341 | 1,890 | 2,630 |

按 Git 快照中的目录逐个统计 Python 文件的换行符。总数包含注释、空行和注册代码。BEHAVIOR 的 814 行规划模块已在目录总数中。RoboCasa365 和 Tabletop S2 两包合计 4,520 行，不包含独立分支上的 RoboDojo，也不含 JSON 布局和包外代码。共享代码按提交区间另查，不能将包内行数加到包含它的区间数字上。

| 开发区间 | 框架内变更的 Python 文件 | 包外涉及的框架文件 | 区间插入与删除 |
|---|---:|---:|---:|
| 厨房 4c8bea5 至 00bd614 | 15 | 11 | +2,530 / −20 |
| S2 00bd614 至 024324f | 16 | 9 | +2,861 / −16 |

两段均只统计 src/cap_harness。区间数字可能包含同期共享代码维护，同一文件也可跨区间出现。缺少逐项开发工时记录，不能折算人天或将全部工程量归给一种算法。

复核口径可在仓库根目录运行以下只读命令。

```bash
for rev in fa00f0e 024324f; do
  for pkg in libero robosuite behavior robocasa365 tabletop_s2; do
    printf '%s %s ' "$rev" "$pkg"
    git ls-tree -r --name-only "$rev" "src/cap_harness/$pkg" |
      grep -E '\.py$' | while read -r path; do git show "$rev:$path"; done | wc -l
  done
done
git ls-tree -r --name-only c7e1123 src/cap_harness/robodojo |
  grep -E '\.py$' | while read -r path; do git show "c7e1123:$path"; done | wc -l
git show fa00f0e:src/cap_harness/behavior/planning.py | wc -l
git diff --numstat 4c8bea5 00bd614 -- 'src/cap_harness/*.py'
git diff --numstat 00bd614 024324f -- 'src/cap_harness/*.py'
```


[统一接口](../../src/cap_harness/protocols.py#L145)下，RoboCasa365 实现[快照恢复](../../src/cap_harness/robocasa365/adapter.py#L403)和[移动后重算目标](../../src/cap_harness/api.py#L1783)，S2 需要[手臂与升降机构联合求解](../../src/cap_harness/tabletop_s2/kinematics.py)和[持件避碰](../../src/cap_harness/tabletop_s2/transit_planner.py)。

[移动操作诊断报告](../robocasa365/2026-12-10_mobile-manipulation_boundary.md)与[覆盖明细](../../outputs/robocasa365-reachability-2026-12-10/remaining_atomic/coverage.json)包含初测与复测。69 局是工程诊断工作量，不能作为模型成功率分母。基准能力边界另见[论文第 5 节](../../ASPIRE.pdf#page=16)。

LIBERO-Pro 沿用上游实现。本地共享几何库对接近单位长度的[四元数再归一化](../../src/cap_harness/geometry.py#L61)（94e1f9a），[手臂到位等待](../../src/cap_harness/libero/adapter.py#L838)改为看关节误差是否仍在收敛（dca2762、99079e5）。这些修正早于本次留出评测，未量化各项对成功率的单独影响。

### 三个新基准分别测到了哪一步

| 基准 | 数据范围 | 解读限制 |
|---|---|---|
| RoboDojo | 环境与双臂规划已接入，H100 未能渲染图像 | 未进入策略评测，不计成功率 |
| RoboCasa365 | v1.1 五题初测 250 局，后续分别复测两项 | 快照修复后未重测全部 250 局 |
| Tabletop S2 | 同一组 4 个开发场景 | 对照失败步骤，详见第 6 页，不能外推整套任务的成功率 |

**RoboDojo 已开展接入，受测试机硬件限制。** 独立分支 `robodojo-phase2` 的提交 `4680664` 接入任务、观测、动作与双臂规划。快照 `c7e1123` 中，适配包包括入口 34 行、环境适配器 1,192 行、动作编码 222 行、规划接入 428 行、任务注册 409 行，共 2,285 行。规划接入复用了基准的 cuRobo 封装。该分支和厨房、装配使用不同代码快照。

- 本机记录可用 `git show c7e1123:docs/robodojo.md` 查看。第 39–48 行记录依赖和资产检查及任务发现，第 63–74 行记录多次启动仍无有效渲染帧，第 107 行起记录框架接入情况。双臂规划的实现见 `git show c7e1123:src/cap_harness/robodojo/planning.py`。
- [NVIDIA Isaac Sim 5.1 硬件要求](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)将没有 RT Core 的 H100 列为不支持的 GPU。这里指该版本的渲染要求，不能外推为 H100 不能运行任何仿真。

## 备查附录　未纳入正文的背景记录（薄适配文献与 RoboDojo 硬件限制）

**什么叫薄**　本报告第 5 页以三行总表对比“当前厚接入”、“薄适配·做法 A（重活上推给模型）”与“薄适配·做法 B（重活下沉给底座 SDK）”三种架构分工。前者只负责观测、单位与判分翻译，后者承担定位、逆解与避障；这是功能分工假设，ASPIRE 没有按行数定义厚薄。[夹爪编码](../../src/cap_harness/tabletop_s2/codec.py#L73)按 (1 − 开度) × 12 毫米换算气缸行程。0 表示闭合，对应 12 毫米。指令转换本身不检查工件是否已抓稳。

**本地评测给了什么。** [S2 生成提示](../../runs/auto_tabletop_s2_dev_smoke/drive.py#L57)限定生成一段 Python 策略。[任务说明](../../runs/auto_tabletop_s2_dev_smoke/drive.py#L150)提供工件尺寸、可用相机、坐标约定和装配约束，并明确可以调用十轴运动工具。[执行器](../../src/cap_harness/runtime.py#L36)限制策略只能显式导入 math，同时[注入构造函数和公开工具](../../src/cap_harness/runtime.py#L261)。这描述的是本次 S2 生成策略的权限，不能外推成 Code Agent 离线开发任意项目的能力上限。

**任务逻辑与接口。** [生成程序第 4 版](../../runs/auto_tabletop_s2_dev_smoke/campaign-20261211T075908558998Z/v04/v04.py#L50)采用第一个报告成功的定位结果。到预抓位置时，它将同一个目标先后传给通用移动、直线移动与十轴转运工具。[移盘子策略](../../outputs/runs/2026-12-03_16-09-17_groupB-curriculum/evosearch_task5/libero-pro/libero_goal_swap/task_5/evosearch_best_code.py#L137)展示了依据观测检查是否抓起、失败后重定位的代码。上游[独立装配判分](../../third_party/Fenglong_EdenSim/tabletop_s2/runtime/evaluators.py)负责判定完成条件。评测条件由人确定、接口实现可交由智能体，是工程分工判断。本次没有测量最低人工投入。

**为什么要补运动工具。** [S2 上游环境说明](../../third_party/Fenglong_EdenSim/tabletop_s2/README.md#L3)列出了物理场景、传感器与评测器。把工件搬到目标位姿仍需要十轴联合求解及持件避障。本报告只描述本地接入的功能缺口。基准未提供现成策略，不代表它没有任何控制接口，也不能推断所有仿真基准的设计用途。

**本地代码。** 第 4 页的 03 是感知和控制工具，04 是环境适配器。统计的目录同时包含两层实现。用 S2 举例，[动作编码](../../src/cap_harness/tabletop_s2/codec.py#L70)将夹爪开度换算成执行器行程，[运动驱动](../../src/cap_harness/tabletop_s2/drivers.py#L1)、[运动学求解](../../src/cap_harness/tabletop_s2/kinematics.py#L99)与[持件避障](../../src/cap_harness/tabletop_s2/transit_planner.py#L1)则实现机器人怎么走。后面三个模块合计 502 + 294 + 366 = 1,162 行。单独的 adapter.py 有 1,208 行，另外 260 行覆盖包入口、注册与动作编码。代码来源包括已有库和经过验证的脚本。2,630 行反映当前实现规模，无法推算最小接口、手写工作量或必要工时。

**两种不同的比较。** 复用现成 SDK、只保留坐标和指令转换，可以在不减少可用动作的情况下精简接入代码。只给智能体原始观测和关节控制，会改变它要解决的问题。我们没有用相同任务、场景、模型与预算做这两类对照，也未验证更换真机 SDK 后的成功率。

**论文能支持到哪里。**

- [CaP-X，§3.1 和 CaP-Bench 结果](https://arxiv.org/html/2603.22435v1)及[正式发表版本](https://proceedings.mlr.press/v306/fu26u.html)讨论了 12 个模型对人工封装动作的依赖。减少封装后成功率总体下降，多轮交互与执行反馈可以缓解。低层 S3、S4 仍提供逆解和分割等工具，不能将其解读为仅输入图像、仅输出电机指令的实验证据。
- [COAP，§3、§4.1、§5](https://arxiv.org/html/2610.12369v1)报告 Claude Opus 5.5 编程智能体离线开发任务程序和共享库。程序利用相机模型、机器人网格、物体形状与桌面高度，库中实现了视觉估计、逆解和碰撞检查。作者报告 RoboDojo 全部 42 题的成功率为 70.24%。仅看泛化任务子集，标准布局为 77.3%，随机布局为 54.1%。不能拿 70.24% 和 54.1% 计算同一批任务的降幅。上述成绩来自论文。本机 H100 缺少光追核心，RoboDojo 未进入策略评测。
- 本报告未对比 VLA 与 Code Policy 的总体优劣，也未证明每个基准都需要同样规模的人工开发。对重复作业的判断依据是本地仿真中既定任务的初始位置扰动，不能外推到未见工件、任意机器人或真实产线。

## 第 4 页（下左）　RoboCasa365 的接入与动作限制

沿用第 4 页的架构编号。01–02 复用程序生成与执行反馈流程，02 按把手改策略。03 沿用定位和手臂规划，新增移动与升降工具。04 接入状态重放、动作和判分。05 处理依赖与资产目录。1,890 行只对应适配包，表中还包含包外改动。

正文把分母限定为四道操作题，便于比较程序检查和物理判分。导航另计，初测为 6/50。开抽屉和入柜复测中的“另测”均指种子 66–80，任务不同，不能视为同一场景的对照。

[快照修复验收](../robocasa365/2026-12-09_v1.2c_serial-caP_horizon_ceiling_analysis.md)记录 task_4 和 task_8 的新建与重放对照。首步 qpos 和 qvel 误差均为零，不能据此推断全部场景的完整轨迹都一致。


- **工作量**　[注册表](../../src/cap_harness/robocasa365/registry.py) 235 行，[动作编码](../../src/cap_harness/robocasa365/codec.py) 123 行，[适配器](../../src/cap_harness/robocasa365/adapter.py) 1,517 行，包入口 15 行，共 1,890 行。框架外层还要注册移动工具、调整启动流程、接入运行检查和批量评测，统计范围见本索引的行数与改动范围。
- **步数**　[串行动作分析](../robocasa365/2026-12-09_v1.2c_serial-caP_horizon_ceiling_analysis.md)记录早期入柜程序的两段长移动合计约 250–290 步，夹爪三次动作共 90 步。含释放和撤手的 500–530 步是对该路径的估算。600 步专项测试中，程序在 518 或 528 步结束，均未达标。原任务的 500 步上限只用于本例，不代表 18 题都用相同步数。串行执行挤压纠错空间，未证明上游为某种特定策略校准上限。
- **逐题筛查**　按[覆盖清单](../../outputs/robocasa365-reachability-2026-12-10/remaining_atomic/coverage.json)的 18 个编号统计。9 题首测与复测共 39 局，6 题补测共 30 局，导航、抽屉、入柜 3 题沿用档案。69 局含复测，既不能当作 69 个独立场景，也不与 250 局模型初测合并。限定底盘基本不动后留下两道候选，只有抽屉有公开工具策略成功记录。微波炉按键 2/3 使用仿真真值，详情见[候选筛查报告](../robocasa365/2026-12-10_mobile-manipulation_boundary.md)。

- **开测前做了什么。** [接入与试跑报告](../robocasa365/2026-12-06_v0.1_smoke_adapter-setup.md)记录了仿真依赖和资产路径冲突。[隔离安装脚本](../../scripts/bootstrap_robocasa.sh#L44)将 MuJoCo、NumPy 的版本与原项目分开处理。[资产准备脚本](../../scripts/download_robocasa_assets.py)和[环境检查](../../validation-artifacts/robocasa365/doctor.json)对应启动前置条件。原有感知和规划服务仍能复用。厨房初测已经过接入开发。
- **机器人控制改变了什么。** [控制编码](../../src/cap_harness/robocasa365/codec.py#L13)默认 13 维，含手臂 7、夹爪 1、底盘 3、躯干 1 及控制模式 1。控制向量的长度不能直接当作机械自由度。[底盘导航](../../src/cap_harness/robocasa365/adapter.py#L1087)、[升降](../../src/cap_harness/robocasa365/adapter.py#L1218)和[移动后重新计算目标](../../src/cap_harness/api.py#L1783)需要配合。首批结果不能说明全部失败由移动控制导致。
- **分母与判断。** 早期 v1.1 的四道操作题中，程序通过 50 + 19 + 49 + 2 = 120 局，任务成功 0/200。加上导航是 170/250 和 6/250。program_ok 表示执行未报错且未因步数上限终止，170 局通过记录中有 142 局正常结束、6 局任务成功、22 局环境截断。其余 80 局中，57 局达到步数上限、17 局以程序报错结束、6 局环境截断且程序未通过。微波炉 50 局均为 program_completed。按键任务的后续仿真真值探针在三个开发场景中成功两次，见[物理诊断](../robocasa365/2026-12-10_mobile-manipulation_boundary.md)。这只验证了所测场景的物理可行性。
- **可重复性。** v1.1 审计报告第 79–81 行记录首步速度 0.139129 与 0.030380，前者约为后者的 4.58 倍。[快照恢复](../../src/cap_harness/robocasa365/adapter.py#L403)与[保存](../../src/cap_harness/robocasa365/adapter.py#L442)补齐场景模型、控制和求解状态。后续抽屉和入柜为分项诊断，不能倒推修复后 250 局的整体成功率。

[运行器判定逻辑](../../src/cap_harness/run.py#L438)分别保存程序状态和环境评分。取 v1.1 各任务 validation_result.json 指定的运行，按 outcome.json 逐局汇总。[汇总与审计记录](../robocasa365/2026-12-08_v1.1_atomic_seen_5tasks_target_groupA_deepseek-flash.md)解释了归档重跑和旧快照问题。

| 任务 | 程序通过 | 任务成功 | 原始记录 |
|---|---:|---:|---|
| 厨房导航 | 50/50 | 6/50 | [逐局结果](../../outputs/runs/2026-12-07_17-51-16_robocasa365-groupA-v1.1-target/robocasa365/atomic_seen/task_4/validation/runs/b98230180d504b48/results) · [策略排查记录](../../outputs/runs/2026-12-07_17-51-16_robocasa365-groupA-v1.1-target/robocasa365/atomic_seen/task_4/findings.md) |
| 启动微波炉 | 50/50 | 0/50 | [逐局结果](../../outputs/runs/2026-12-07_17-51-16_robocasa365-groupA-v1.1-target/robocasa365/atomic_seen/task_16/validation/runs/7e475c1d2d9ad49b/results) · [策略排查记录](../../outputs/runs/2026-12-07_17-51-16_robocasa365-groupA-v1.1-target/robocasa365/atomic_seen/task_16/findings.md) |
| 开抽屉 | 19/50 | 0/50 | [逐局结果](../../outputs/runs/2026-12-07_17-51-16_robocasa365-groupA-v1.1-target/robocasa365/atomic_seen/task_6/validation/runs/e433f7ef41108da2/results) · [策略排查记录](../../outputs/runs/2026-12-07_17-51-16_robocasa365-groupA-v1.1-target/robocasa365/atomic_seen/task_6/findings.md) |
| 开柜门 | 49/50 | 0/50 | [逐局结果](../../outputs/runs/2026-12-07_17-51-16_robocasa365-groupA-v1.1-target/robocasa365/atomic_seen/task_5/validation/runs/0858b3f6b1d732a9/results) · [策略排查记录](../../outputs/runs/2026-12-07_17-51-16_robocasa365-groupA-v1.1-target/robocasa365/atomic_seen/task_5/findings.md) |
| 物体入柜 | 2/50 | 0/50 | [逐局结果](../../outputs/runs/2026-12-07_17-51-16_robocasa365-groupA-v1.1-target/robocasa365/atomic_seen/task_8/validation/runs/0b5b21861753437e/results) · [策略排查记录](../../outputs/runs/2026-12-07_17-51-16_robocasa365-groupA-v1.1-target/robocasa365/atomic_seen/task_8/findings.md) |

- 开抽屉采用相同的 15 个开发场景，已核对每局场景指纹。[策略改动](../../outputs/runs/2026-12-09_03-53-12_robocasa365-v1.2b-approach-smoke-target/robocasa365/atomic_seen/task_6/code/CHANGELOG.md)与逐版成功数对应，[v06](../../outputs/runs/2026-12-09_03-53-12_robocasa365-v1.2b-approach-smoke-target/robocasa365/atomic_seen/task_6/debug/attempts/v06/results.jsonl) 0/15、[v07](../../outputs/runs/2026-12-09_03-53-12_robocasa365-v1.2b-approach-smoke-target/robocasa365/atomic_seen/task_6/debug/attempts/v07/results.jsonl) 12/15、[v08](../../outputs/runs/2026-12-09_03-53-12_robocasa365-v1.2b-approach-smoke-target/robocasa365/atomic_seen/task_6/debug/attempts/v08/results.jsonl) 14/15。[另测](../../outputs/runs/2026-12-09_03-53-12_robocasa365-v1.2b-approach-smoke-target/robocasa365/atomic_seen/task_6/debug/holdout/results.jsonl) 11/15，[成功分支核查](../../outputs/runs/2026-12-09_13-03-47_robocasa365-v1-3-1000step-smoke-task8/diagnostics/base_navigation_seed66/check_task6.log)均只动手臂。该目录中另测指种子 66–80。
- 入柜的[上游判定](../../third_party/robocasa365/robocasa/environments/kitchen/atomic/kitchen_pick_place.py#L127)同时要求入柜和[夹爪离物体超过 25 厘米](../../third_party/robocasa365/robocasa/utils/object_utils.py#L645)。1000 步诊断的[开发集](../../outputs/runs/2026-12-09_13-03-47_robocasa365-v1-3-1000step-smoke-task8/robocasa365/atomic_seen/task_8/debug/attempts/v06/results.jsonl) 2/15，[另测](../../outputs/runs/2026-12-09_13-03-47_robocasa365-v1-3-1000step-smoke-task8/robocasa365/atomic_seen/task_8/debug/holdout/results.jsonl) 0/15。种子 66 的[原路径](../../outputs/runs/2026-12-09_13-03-47_robocasa365-v1-3-1000step-smoke-task8/diagnostics/base_navigation_seed66/replay-as_recorded.jsonl)、[一侧](../../outputs/runs/2026-12-09_13-03-47_robocasa365-v1-3-1000step-smoke-task8/diagnostics/base_navigation_seed66/replay-side_negative.log)与[另一侧](../../outputs/runs/2026-12-09_13-03-47_robocasa365-v1-3-1000step-smoke-task8/diagnostics/base_navigation_seed66/replay-side_positive.log)重放只覆盖所测路径。
- 另一次 5 例小样本测试使用不同配置，[抽屉](../../outputs/runs/2026-12-10_08-10-43_sol62-task6-8/robocasa365/atomic_seen/task_6/findings.md)和[入柜](../../outputs/runs/2026-12-10_08-10-43_sol62-task6-8/robocasa365/atomic_seen/task_8/findings.md)另测均 0/5。样本、程序和分布不同，不与前述 15 例合并，不能将 11/15 外推为通用水平。

## 第 4 页（下右）　Tabletop S2 的代码分工与失败位置

05 通过[安装脚本](../../scripts/bootstrap_tabletop_s2.sh#L12)固定场景版本并校验资源。04 对接上游的状态、控制和判分。03 [保留原调用方式并切换默认规划器](../../src/cap_harness/api.py#L1393)，新增运动代码。01–02 沿用程序生成与反馈修改流程，见[生成驱动](../../runs/auto_tabletop_s2_dev_smoke/drive.py)和下方四版记录，未完整复跑 LIBERO-Pro 的课程与技能验证。

固定程序也调用物体定位工具，另用[工件点云估计中心](../../runs/auto_tabletop_s2_dev_smoke/s3-generic-policy-r4/frozen_policy.py#L137)，并在[工件附近的深度点中估计方向](../../runs/auto_tabletop_s2_dev_smoke/s3-generic-policy-r4/frozen_policy.py#L642)。[对齐部分](../../runs/auto_tabletop_s2_dev_smoke/s3-generic-policy-r4/frozen_policy.py#L782)尝试对齐姿势。两个程序有多处差异，抓起工件的差别不能单独归因于其中一个处理步骤。

[上游说明](../../third_party/Fenglong_EdenSim/tabletop_s2/README.md)中的 policy-free 指环境不随附任务策略，仍有观察、[执行器控制与物理步进](../../third_party/Fenglong_EdenSim/tabletop_s2/runtime/plant.py)和[装配判分](../../third_party/Fenglong_EdenSim/tabletop_s2/runtime/evaluators.py)。本地将这些能力封装为 ASPIRE 能调用的工具，采用已有库和通过验证的脚本。下表统计当前适配包的文件规模，不能推断所有行都在首次试跑前从零编写。

| 本地模块 | 行数 | 对应工作 |
|---|---:|---|
| [包入口](../../src/cap_harness/tabletop_s2/__init__.py)与[任务注册](../../src/cap_harness/tabletop_s2/registry.py) | 18 + 155 | 载入工位布局，生成任务信息 |
| [动作编码](../../src/cap_harness/tabletop_s2/codec.py#L70) | 87 | 将手臂关节目标和夹爪指令转为执行器输入 |
| [环境适配](../../src/cap_harness/tabletop_s2/adapter.py) | 1,208 | 处理相机、关节状态、物理步进、阶段得分和状态检查 |
| [运动驱动](../../src/cap_harness/tabletop_s2/drivers.py) | 502 | 由固定程序中已验证的实现整理出直线移动、抓抬和搬运等功能 |
| [运动学](../../src/cap_harness/tabletop_s2/kinematics.py) | 294 | 求解目标位姿所需的关节角 |
| [转运规划](../../src/cap_harness/tabletop_s2/transit_planner.py) | 366 | 检查关节、路径与持件碰撞限制 |

三组分别为 260、1,208 和 1,162 行。本索引按文件归组，适配器内也有与运动有关的逻辑。另有[环境安装](../../scripts/bootstrap_tabletop_s2.sh)、[规划器输入测试](../../tests/test_tabletop_s2_planner_inputs.py)、[持件运动回归测试](../../tests/test_tabletop_s2_transit_regression.py)和[固定诊断程序](../../runs/auto_tabletop_s2_dev_smoke/s3-generic-policy-r4/frozen_policy.py)，均不计入包内行数。

- [关节求解实现](../../src/cap_harness/tabletop_s2/kinematics.py#L99)允许左臂 7 个关节单独规划，或加上升降机构的 3 个关节。并非全部运动都使用 10 个关节。模型生成和固定诊断程序采用不同方法，抓抬差异不足以单独证明某个模块的净贡献。

- [原始生成日志](../../runs/auto_tabletop_s2_dev_smoke/campaign-20261211T075908558998Z/gen_log.jsonl)记录 15 次运行，[补测](../../runs/auto_tabletop_s2_dev_smoke/campaign-20261211T075908558998Z/supplemental-eval/gen_log.jsonl)补齐 v04 最后一例。[四版汇总](../../runs/auto_tabletop_s2_dev_smoke/campaign-20261211T075908558998Z/evolution-summary.json)的 observations 给出每次定位调用的相对路径。16 次均使用同一组 4 个开发场景，均执行 12 个控制步。16 份原始点云的第一维跨度为 5.119–5.213 米，约为 0.095 米直径的 54–55 倍，不能解读成工件实际变大。
- [一次原始定位输出](../../runs/auto_tabletop_s2_dev_smoke/campaign-20261211T075908558998Z/v01/case-00/tabletop_s2/dev_smoke_4/00-s2-tabletop-insert/0001/run-20261211T080143.788008Z-776c0cd8/trace/calls/call-000003-localize-object/output.json)中，geometry.extents 第一维为 5.119 米。[定位实现](../../src/cap_harness/api.py#L1150)在生成点云与几何信息后返回成功。[v04](../../runs/auto_tabletop_s2_dev_smoke/campaign-20261211T075908558998Z/v04/v04.py#L50)采用首次返回成功的结果，[预抓目标](../../runs/auto_tabletop_s2_dev_smoke/campaign-20261211T075908558998Z/v04/v04.py#L86)为估计中心上方 0.12 米。[下一轮输入示例](../../runs/auto_tabletop_s2_dev_smoke/campaign-20261211T075908558998Z/v04/prompt.json)列出运动错误，未带回点云尺寸。未做只改定位的对照。
- [固定策略 r4](../../runs/auto_tabletop_s2_dev_smoke/s3-generic-policy-r4/summary.json)按 cases 的 milestones 和 policy_error 统计。[评分源码](../../src/cap_harness/tabletop_s2/adapter.py#L555)给出完整条件。
- [独立工程重放](../../logs/pregrasp_tcp_audit/replay.log)和[首次修复验证](../../logs/pregrasp_tcp_audit/verification_1/raw.log)对应[等待腰轴稳定的实现](../../src/cap_harness/tabletop_s2/adapter.py#L269)。同一预抓目标上，重放日志中 live_site 的位置误差为 30.6085 毫米，复验中 measured TCP error 为 0.050 毫米。该单例使用理想传感器，不计入四场景结果，不能据此推断装配全程精度。

## 第 5 页　阶段结论的证据范围

- **解释边界。** LIBERO-Pro 采用追加调试后的冻结策略，厨房初测为 v1.1 空库方案，S2 为四场景开发诊断。三者任务、预算、模型配置和数据划分有别。分数并列用于说明问题出现在哪个阶段，不用于估计缺少适配造成的净损失。
