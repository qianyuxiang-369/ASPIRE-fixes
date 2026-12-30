# P9.8　经验评价和独立复验

本轮**没有向共享经验库写入新结论**。独立验证者按两轮预算各提交一份程序。两轮都没有完成目标，也没有执行到需要核验的几何比较。任务复现失败与候选经验尚未被检验是两个不同的结论。

## 作者给了什么

原生 [campaign](../../../../.claude/skills/iterative-debugging/scripts/campaign.py) 校验 `skill_report.json`，并以文件名和正文计算共享经验库版本。正式对照及复验的库标识均为 `6d571ce792b04d0c`。新加的 [PyRobot 操作说明](../../../../.claude/skills/iterative-debugging/pyrobot-practice.md) 由工作流散列和实际提示单独覆盖。只有 [finish](../../../../.claude/skills/iterative-debugging/scripts/pyrobot_worker.py) 成功才会提交报告。另两名作者没有交卷，未补记评价。

| 组别 | 实交报告 | 评价条数 | 认为有用 | 认为不适用 | 有提案的作者 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 11 | 11 | 3 | 8 | 0 |
| B | 4 | 4 | 0 | 4 | 0 |
| C | 4 | 18 | 16 | 2 | 0 |
| D | 11 | 40 | 37 | 3 | 5 |

同一作者可评价多份技能。原托管版本只能评价一份 SDK 说明。各组可见经验不同，不能把作者自报有用率相减当成任务收益。新增对 `misleading` 与 `wrong` 的支持有测试覆盖，未观察到本轮作者实际给出这两种评价。

[原生派发](../../../../.claude/skills/iterative-debugging/scripts/dispatch.py) 暂存六条候选并完成 lint。语法和引用通过不说明经验正确。以下均为待核验主张。

| 来源 | 提案 | 本次处理 |
| --- | --- | --- |
| DS21 | 多视角可见面被截断时，独立投影的平面点与最大连通片是否能互相校验 | 在独立副本做真实复验 |
| DS22 | 增补几何抓取函数的合法采样范围 | 已由源码和边界测试确认，补在函数契约，未作为操作经验晋升 |
| DS32 | 用相邻关节目标的最大变化发现潜在异常 | 保留为一个通用计算片段。没有验证具体运动风险或改善收益 |
| DF21 | 掌心与 TCP 偏移的理解，以及特定抬升方式的运动学风险 | 两条涉及该手型、姿态和求解器的解释。没有独立证据支持上升为通则 |
| DF31 | 对灵巧手闭合方向的推断 | 可核查坐标定义，不能由此断定最优抓取方向 |

## 隔离验证发生了什么

使用 [原生验证规范](../../../../.claude/skills/iterative-debugging/verifier-prompt.md) 的独立阅读限制、每次 5 个开发工况、最多两次、任一版至少 4/5 达标标准。选取 DS21 是因为它提出可迁移的测量核验思路，没有提供完整程序、场景量值或操作顺序。选取一条是为了验证经验流程，不用于衡量所有提案的有效性。

1. [独立入口](../../../../.claude/skills/iterative-debugging/scripts/pyrobot_verify.py) 复用原生暂存、检查和报告格式。给验证者展示提案本身、共享通用摘录、公开任务和必要的模型信息。移除私有实验理由、独立成绩、作者历史。审阅公开稿后按提示全文 SHA-256 确认派发。已完成报告绑定源报告，换源后不能复用。过期报告的状态回到待验证。
2. 真实 Terra high 使用全新上下文和独立台账，使用相同仿真能力。实际调用 `observe` 4 次、`describe` 6 次、`submit` 2 次、`inspect_trial` 5 次。只接收自己开发扫测的证据。共检查 1 份实发提示和 17 份回复，未发现工作区路径、工况身份、仿真真值字段、禁用接口或凭据特征。字段筛查有局限，不代替人工审核候选内容。
3. 复核两个程序从工具参数、源码、日志到仿真执行的 SHA-256，逐场重算 `program_ok && task_success`，校验 10 个录像、170 帧。约 174 秒。第一次程序 5/5 正常结束，但没有执行搬运。第二次 5/5 均在支撑高度搜索时失败，报可用深度点不足。两次均为零运动步、0/5。另有初始观察一次，未算作正式试次。
4. [原生进度统计](../../../../.claude/skills/iterative-debugging/scripts/gen_progress.py) 记录复现尝试为 `refuted`，提案按机制另记 `untested`。没有晋升、重新抽题或继续重试。即便未来同任务通过，也须验证适用前提及其他任务的可迁移性。

## 本地复查

相对于 `outputs/pyrobot-p9/alignment`，查看 `analysis/skills.csv`、`verification/index.json`、`verification/proof.json`、`audit/verifycheck.py`。DS21 目录为 `verification/DS21/campaign/verification/pyrobot-sim__g1_swap__task_2/`，其中 `review.md`、`verifier/`、`campaign/` 与 `verification_report.json` 分别对应公开稿、模型对话、自有试验和独立结论。验证稿 SHA-256 为 `f5294bbcaa09c7d02b0854d846446b5fef374fa80ceba531574e9adf721e1cb2`。验证代码基于 B/C/D 快照再叠加 `verification/verification-changes.tar.gz`，用 `verification/verification.sha256` 核对。此次验证和 P9.7 属于专项验收，均未并入 P9.6 正式对照。
