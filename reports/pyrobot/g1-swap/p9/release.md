# P9 版本与回归记录

[结果与离线回放](README.md) · [使用方法](../../../../docs/pyrobot-p9.md) · [17 项能力清单](alignment.md)

## 发布版本和实验版本

Git 标签 `pyrobot-p9` 固定 ASPIRE 的 PyRobot 开发线，包含自 `a813d2de3507c2996f4f9945eb470c1637d3aa72` 以来的 P7、P8 和 P9 工作。可以用 `git worktree add --detach ../ASPIRE-p9 pyrobot-p9` 单独检出，再按[安装说明](../../../../docs/pyrobot.md)配置隔离环境。新代码需使用新的实验目录，历史批次仍用各自原始快照恢复。

正式研究完成后又进行了兼容性修正和代码整理。正式结果对应各自的运行版本。发布核验使用原始策略，没有追加模型生成或改动成绩。

| 适用范围 | 原实验服务器上的快照 |
| --- | --- |
| A 原有托管方式 | `study/a/baseline/` 源包 SHA-256 前 16 位 `fbd61f8b7c9713cd` |
| B/C/D 正式改造版 | `study/b/improved/` 源包前 16 位 `9f754bb539e36ef3`，见[原有协议](protocol.md) |
| 提交整理前的本地收尾版 | `p9-stable/README.md` 和 `p9-stable/ASPIRE.tar.gz`，包含[兼容性修补](compatibility.md)、[独立验证](verification.md)、回归测试和文档 |

本页的本地路径以 `outputs/pyrobot-p9/alignment/` 为根目录。`audit/merged.json` 记录当时合入前后的源码、测试和操作文档。研究调度脚本、模型日志、阅读包及完整录像仅保留在实验服务器。正式入口不依赖这些文件。

## 发布前复核

本次沿用[原有评分协议](protocol.md)，没有降低物理门槛。发布复核的本地日志在 `outputs/pyrobot-p9/release-audit/`。早期结果见 [P7](../p7/p7.5/README.md) 和 [P8](../p8/README.md)。

| 检查 | 结论 |
| --- | --- |
| 会话权限 | 定位任务的 SDK 报告 8 个接口，其中 4 个运动方法在只读会话不可用。工具目录和提交预检改用会话可用权限，同时保留原始 SDK 结果。连续两次发现复用了同一段仿真观测。含运动调用的原策略两次都在批量执行前被拦截，提交计数仍为零 |
| 接口覆盖 | 官方 12 个标准方法和 3 个仿真扩展的签名、参数名与注册信息一致。`close()` 由会话管理。检查 32 种算法开关组合，均与策略函数目录一致 |
| 工具与记录 | 合并视觉和规划的重复注册，复用单次参数绑定生成调用日志。Codex 通过变量名转发启用的算法服务配置。用本地 MCP 测试进程验证配置值能传到子进程，启动参数记录只含变量名 |
| 任务边界 | G1-swap 的工具几何、接触和滑移评估共用 [手部标定](../../../../scripts/pyrobot_swap/hand.json)。定位、放置和旁物位移共用原有的 10 mm 容差。参考程序仅在显式准备姿态或直接运行示例时导入。任务约束保留在[任务目录](../../../../src/cap_harness/pyrobot/tasks.py)和场景评测器中 |
| 历史兼容 | 核对 22 个任务的 23 份作者提示和工具名单，逐字节核对并预检 164 个历史版本，核验 10 个正式冻结包。没有要求模型再作答 |
| 原样回放 | 开发工况 51，DS31 v00 交换失败，DS31 v01 交换成功，DS21 v02 和 AS21 v00 搬运成功。四场完整轨迹的 SHA-256 均与原记录相同。另从 Git 导出的干净副本运行[文档命令](README.md)，DS31 v01 轨迹仍一致 |
| 发布回归 | ASPIRE `tests/` 全部 948 项均有通过记录，其中原有 946 项，新增权限和配置传递两项。全仓运行 929 项通过、19 项因环境依赖跳过。MuJoCo 环境补足 18 项，cuRobo 环境补足 1 项。按测试编号去重，明细见本地 `release-full-summary.json` |
| 独立检查 | SDK 17 项、Backend 969 项、G1-swap 脚本 10 项、空载轨迹 2 项、FakeRobot 权限 1 项与历史回放 7 项通过。第三方仍有弃用警告。干净副本专项复跑 90 项通过。53 个变更的 Python 文件通过 Ruff 检查和格式检查 |

本次选录了 [DS31 的两个版本和 DS21 的搬运策略](policies/SHA256SUMS)，供离线核对。DS31 首版保留为失败样本。完整运行日志、录像与策略包不随仓库发布。通过仿真回归不代表具备真机运行条件。

## 实际改动与复查

- [用户任务](../../../../src/cap_harness/pyrobot/tasks.py)、[匹配和运行](../../../../src/cap_harness/pyrobot/fix.py)及[机器人资料](../../../../scripts/pyrobot_swap/hand.json)分开处理。保留标定，删除与特定目标物体绑定的朝向提示。
- [原生分派](../../../../.claude/skills/iterative-debugging/scripts/dispatch.py)按角色加载[精简的执行约定](../../../../.claude/skills/iterative-debugging/pyrobot-worker.md)、[通用经验摘录](../../../../src/cap_harness/pyrobot/guidance.py)及[工具说明](../../../../src/cap_harness/pyrobot/extensions.py)。删掉托管分支先拼接又丢弃的内容。复用已有算法、库和注册信息。
- [作者工具](../../../../.claude/skills/iterative-debugging/scripts/pyrobot_worker.py)复用[已有事件和视频](../../../../.claude/skills/iterative-debugging/scripts/pyrobot_evidence.py)，将[开发反馈](../../../../experiments/pyrobot/feedback.py)与评测分开。失败证据不改得分。独立验证走单独的公开稿，提案保留，不再写死为空，未通过复核的建议不进正式库。
- 用合并版复原 B/C/D 及两次标准入口共 22 个任务的 23 份实发提示。正文、工具名单和已复核的验证者提示一致，见对照记录（`regression/delivery.json`）。这里验证的是交给模型的材料，不能据此断言再生成一次会得到相同程序。
- 作者侧字段扫描覆盖 A 的 371 份和 B/C/D 的 712 份提示或工具回复。A 的 15 条命中（`audit/privacy-a.csv`）均为 AF21 检查自己 v02 时回显的 `'red_xy': [red_x, red_y]` 源码片段。B/C/D 未命中。扫描只能发现已列特征，仍需要[来源审查](../../../../experiments/pyrobot/deployment.py)及独立复核。
- 164 份已经提交的正式程序逐份兼容性检查。修补后的六个专项案例（`regression/post-patch-cases.json`）保留原轨迹和成败。最终工作区再抽验 DS31、DS32、DF21（`regression/integrated.json`），两场成功和一场原有错误均复现。此项只检查合入行为。

## 提交整理前的原始回归

按完整测试标识核对，补跑只填缺失项，不累计重复通过。以 `regression/complete.json` 及同目录各份 JUnit 原件为准。原有 922 项保留，其中两项冻结检查扩成参数组合，新增 24 项。

| 范围 | 首次结果 | 补测和结论 |
| --- | --- | --- |
| ASPIRE `tests/` | 926 通过、19 跳过、1 失败，456.88 秒 | 分环境和两次录像复验后，946 个不同测试均有通过记录 |
| G1 仿真、环境和规划 | 39、18、1 项各自通过 | 依次补足 17、1、1 项。另有 10 项在 `scripts/pyrobot_swap/test_swap.py`，不并入 946 |
| SDK | 17 通过 | 离线检查，未访问设备 |
| Backend | 963 通过、2 个模块跳过 | 另在 MuJoCo 环境启用 EGL 及渲染测试，两个模块的 6 项均通过，合计 969 |
| 历史接口与策略 | 指定历史回放及旧请求的 7 项通过，8 项未选 | 使用测试夹具，含 6 份历史 Agent 策略。与正式研究中脱离模型的配对回放分开 |
| 静态检查 | Ruff 检查和格式检查通过，覆盖 31 个 Python 文件 | Git 差异空白检查通过。第三方弃用警告仍保留 |

**首轮失败仍需留意。** `test_action_stream_follows_commands_not_measurements` 使用模拟 YAM，首次只录到命令更新前的一帧。两次单独运行同一组测试均 5/5，各录到 5 帧并包含更新后的命令。旧回归也曾出现此项波动。没有修改录制器、放宽断言或删掉首轮，尚不能断言具体调度原因。见采样时间（`regression/yam-sampling.json`）。

## 保存与回退范围

六套隔离环境和全仓测试环境分别留有版本清单。官方依赖沿用[原锁定版本](../../../../docs/pyrobot.md)，在 `.venv-pyrobot/repos` 下逐项核对 822 个文件，未修改 SDK、Backend、rosbridge 或仿真资产。两个实验独占的算法服务在工作结束后已释放。没有连接真机。

SHA-256 清单（`p9-stable/SHA256SUMS`）覆盖归档、正反向恢复所需补丁及清单。`from-p8.patch` 以 P8 稳定包为起点。`from-head.patch` 以 Git 基点为起点，含继承的未提交修改。复查请使用新目录。正式对照及 P8 封存资料单独核对，离线阅读包中的 308 项已与本地原件逐项比对。盲测结果一旦打开，下一次只能用作历史回归。
