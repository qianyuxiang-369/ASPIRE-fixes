# 原生能力对齐清单

[改造前源码、准确行号、原生实验和差异原因](audit.md)与下表按编号对应。前者固定在 `upstream/main@fa00f0ef` 和 P8.6 的实际运行版本，不能用合并后的行号去定位历史实现。下表链接为工作区收尾版本。列出的结果来自正式对照或单列的专项验收。

分类说明如下。**1** 沿用原生实现。**2** 在 PyRobot 侧做必要适配。**3** 原方案有明确的不适用条件。**4** 受外部模型、接口或设备条件限制。**5** 暂缓，说明后续启动条件。按具体能力区分，不能把方法名相同当成语义或效果相同。

| 项 | 原生机制和改造前差异 | 分类及实际处置 | 验收和剩余限制 |
| --- | --- | --- | --- |
| 01 用户目标 | [TaskContext](../../../../src/cap_harness/contracts.py) 及 [API](../../../../src/cap_harness/api.py) 按注册任务提供指令。旧入口已有意图匹配，但不易区分原话、评分和标定 | **2**　[注册表](../../../../src/cap_harness/pyrobot/tasks.py) 使用原生上下文，分字段呈现。[入口](../../../../src/cap_harness/pyrobot/fix.py) 保留原话和冲突检查 | [20/20 意图检查](entrance.md)，含两次完整运行。仅四个登记目标，没有任意任务的自动评分 |
| 02 机器人和相机 | [LIBERO](../../../../src/cap_harness/libero/adapter.py)、[Robosuite](../../../../src/cap_harness/robosuite/adapter.py)、[YAM](../../../../src/cap_harness/yam_real/adapter.py) 分别装配。原任务把手轴和物体方向绑在一起 | **2**　保留 [SDK 反射](../../../../src/cap_harness/pyrobot/native.py) 和实时观测。[手部配置](../../../../scripts/pyrobot_swap/hand.json) 标明出处、联动、局部轴与掌心。删除物体朝向暗示 | A～D 共用。短句入口拿到三视图和八项当前 SDK 方法。模拟左手配置不能直接套在真机上 |
| 03 Prompt 组装 | [主模板](../../../../.claude/skills/iterative-debugging/main-agent-prompt.md) 和 [作者模板](../../../../.claude/skills/iterative-debugging/subagent-prompt.md) 说明分工。托管分支组装后整体覆盖，作者没收到预期信息 | **2**　[dispatch](../../../../.claude/skills/iterative-debugging/scripts/dispatch.py) 直接按作者权限组装公开内容。保留短协议和角色隔离 | [实际发出文本](implementation.md)逐组核对。托管作者不能访问协调者文件，不能直接照搬全模板 |
| 04 操作经验 | [共享库](../../../../.claude/skills/iterative-debugging/skills/) 含探索、定位、抓取、搬运和操作。过去只注入一份 SDK 笔记，作者没有自行读文件的工具 | **2**　[读取经过核对的原文段落](../../../../src/cap_harness/pyrobot/guidance.py)，补充[工具和反馈语义](../../../../.claude/skills/iterative-debugging/pyrobot-practice.md) | [报告](verification.md)中 C/D 出现五类原生文件的评价。上游段落结构变化后需复核摘录，作者好评不能证明性能提高 |
| 05 能力发现 | 原生 API 提供能力图。旧托管接口把长说明一次性返回，函数约束和成本容易漏读 | **2**　[统一注册数据](../../../../src/cap_harness/pyrobot/extensions.py)用于目录、查询、预检和部署，按需返回签名、记录字段、单位、预算和替代方法 | 8 项 SDK 和 17 项选配算法对照通过。B/D 交卷的 15 人都用过 `describe`，不保证理解 |
| 06 规划和抓取 | 原生运动策略面向各自机械臂。已有 G1 [候选](../../../../src/cap_harness/pyrobot/grasps.py)、[路径](../../../../src/cap_harness/pyrobot/planning.py)和[场景](../../../../src/cap_harness/pyrobot/scene.py)工具，选择与拒绝原因不清楚 | **2**　保留原算法，明确平台限制、空载与持物差异。两条规划入口共用位姿解释，收尾才补充部分报错定位 | [实际调用](study.md)与[原程序诊断](compatibility.md)。有候选、有逆解、有轨迹、握稳是四个条件。未见两种高成本算法带来完整任务成功 |
| 07 探索 | 共享模板要求探索。托管作者已能看首场，仅可探索自己的开发记录 | **2**　[Worker](../../../../.claude/skills/iterative-debugging/scripts/pyrobot_worker.py) 依配置返回任务、图像、实测状态、字段与余额。保留只读探针 | 110 次正式作者初始观察及探针执行。初始观测不代表所有工况，策略要自行重新测量 |
| 08 执行和记录 | [单场](../../../../src/cap_harness/run.py)、[批量](../../../../src/cap_harness/batch.py) 和原生产物已在用 | **1**　继续用相同单场和批量调度，保留 SDK 专用的 [AST 和签名检查](../../../../src/cap_harness/pyrobot/sdk_policy.py) | 164 个正式版本、2,460 场开发。23 次预检拒绝未启动整批。依赖运行值的错误仍可能进入仿真 |
| 09 失败证据 | 原生记录有图和轨迹，旧作者只能靠动作记录及主动采集。开发录像不能按需读 | **2**　[事件](../../../../scripts/pyrobot_swap/events.py) 对齐视频时钟，[原生掩码渲染](../../../../src/cap_harness/artifacts.py) 和 [取证工具](../../../../.claude/skills/iterative-debugging/scripts/pyrobot_evidence.py) 复用已有图像、调用与录像 | 匿名读片验证后，正式有权限的 15 人中 5 人调取成功，共 11 次、22 图。取样帧无法排除短暂接触，仍需事件证据 |
| 10 自主修订 | 原生按主要失败原因修订。此前换名可绕同模式预算，退化证据分散 | **2**　[开发反馈](../../../../experiments/pyrobot/feedback.py) 和 Worker 对同工况列出改善与退化，核验提交身份、名称和历史 | [134 次相邻修订](study.md) 中 23 次开发通过数提高、2 次降低。没有声称不同描述都能自动归成同一语义 |
| 11 选版 | 原生先看成功再看程序可靠性和复杂度。PyRobot 已细分风险及局部进展 | **2**　保留统一的可解释排序，另存有进展的失败版本，不取代正式选定版本 | [逐版核对](measurements.md)。CT32 的中间抬升没有折算为得分。选版不能参考盲测 |
| 12 来源 | 原生禁止真值和硬编码尺寸。光限制目录不能阻止记住测量值 | **2**　`finish` 声明和[封装检查](../../../../experiments/pyrobot/deployment.py)绑定，实验另做独立来源审查 | BT22 盲测 35/50，来源未确认，禁止打包。人和模型都可能错判，数值语义不能靠字段检查完全确定 |
| 13 独立评测 | [原生验证脚本](../../../../.claude/skills/iterative-debugging/scripts/run_validation.py) 与 [分区](../../../../.claude/skills/iterative-debugging/scripts/campaign.py) 已接入 | **1**　保留独立进程和历史分区。额外的配对新盲测只在选定 SHA 后运行 | 30 位交卷者各 50 场。不同程序复用相同工况。1,500 个选版结果不是 1,500 次独立生成 |
| 14 经验评价 | 原生有四档评价和两类提案，旧托管实现限定两档并清空提案 | **2**　复用原生报告校验和库标识，开放基于证据的负面评价、修改和新增建议 | [六个候选](verification.md)来自五位作者。提交失败任务也可保留发现 |
| 15 独立 Verifier | [独立验证模板](../../../../.claude/skills/iterative-debugging/verifier-prompt.md) 有标准，但原共享调度会带出作者评测信息，旧托管链路缺少隔离验证 | **2**　[独立入口](../../../../.claude/skills/iterative-debugging/scripts/pyrobot_verify.py) 复用暂存、检查、五场门槛和工具通道。屏蔽私有证据，按复核稿摘要启动 | 一次真实复验，两版均 0/5，提案机制未检验，未晋升。即使通过也不自动共享 |
| 16 EvoSearch | [已有结果身份核验](../../../../.claude/skills/evosearch/scripts/evosearch_eval.py) 与种群搜索分开 | **1**　续跑沿用身份比对。**5**　种群变异会改变作者数和计算预算，本轮未加 | [中断记录](recovery.md)显示原件保持一致，相关回归覆盖。要回答搜索收益时才做等预算对照 |
| 17 冻结与独立运行 | 原生产物随环境封存，SDK 需再核对能力、调用参数和观测来源 | **2**　保留 `assessment.json`、源码哈希及 [离线部署检查](../../../../experiments/pyrobot/deployment.py)，验证时单独进程运行，无 LLM | 11 份四段复现，10 份仿真候选。40/40 配对复播一致，含未成功的场次。依赖的算法服务仍需就绪 |

## 有依据的保留和暂缓

| 范围 | 分类和理由 | 再启动条件 |
| --- | --- | --- |
| Panda 指宽、LIBERO 夹爪技巧、YAM 站点指令及直接读取其它作者目录 | **3**　机器人、控制器、信息权限不同。保留 SDK 本身公开的参数与返回语义 | 目标恰为对应设备时采用该设备的原生适配 |
| 当前现场头部深度和标定、灵巧手、运动许可、连续轨迹 | **4**　只有历史文件，不能从模拟或旧状态推断当前设备能力。未连接真机 | 设备方提供同期配置和观测，后续独立授权后另行验收 |
| DeepSeek 确切推理强度与计费 | **4**　网关未提供可独立核实的档位和完整计数 | 先解决可观测性和工具协议，保留停机条件 |
| 自动晋升经验、强制用指定算法、追加同题冷启动 | **5**　尚无独立机制证据，干预会影响正式可比性 | 出现可验证、可迁移的候选，或具体的算法故障假设，再进行小规模配对 |

这里的验收范围限 G1-swap 和已有回归。复用跨任务工程机制的证据强于机械操作的跨场景泛化证据。
