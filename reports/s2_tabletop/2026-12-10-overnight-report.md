# Tabletop S2 晨检报告

## 1. 完成状态与本地提交

| 阶段 | 状态 | 验收结果与提交 |
| --- | --- | --- |
| Stage A | 三轮均未通过，已熔断 | 三处代码修复已留在工作区。第 3 轮完成接近与抓取下探，闭合后的双垫力为 `[0.00, 0.00] N`，无可靠抓持。未提交 commit 1。 |
| Stage B | 未解锁 | 未迁移驱动、锁版、改写观测和评分或生成 Dev 集。未提交 commit 2。 |
| Stage C1 | 未解锁 | 未请求模型 API、生成 `v01` 或运行冒烟评测。 |
| Stage C2 | 未解锁 | 未启动进化链。 |

三轮均从干净 `reset()` 启动，固定 `fixed_robot_v7_success4:0`、`replicate=0` 和 `sensors=ideal`。这一案例只用于 Stage A 的工程体检。三轮都以退出码 1 结束，随后停止后续实验。两次计划提交均未创建，未执行 push。ASPIRE HEAD 为 `00bd614c1358411cd561ed53d80d1a48d5100a90`。上游 HEAD 为 `1be936f11fb360b43f782a42ac27fdb87c2aa2e9`，结束时上游工作树干净。

## 2. Stage A 原始轨迹与首个异常

| 轮次 | 原始记录 | 首个可核查异常 |
| --- | --- | --- |
| 1 | `transit sync failed … joint error 0.5113 rad exceeds the 0.070 rad tolerance` | 抓取预位的关节跟踪失败。该轮只留下控制台诊断，尚未开始采集逐帧持件数据。 |
| 2 | `t=3.620s pads_N=[48.64  0.] tcp_error_mm=22.49 disk_shift_mm=[3.31 -41.82 6.86]` | 逐帧记录在仿真 `t=2.058 s` 已出现 `+1.23°` 工件偏航，此时双垫力为 `[0, 0] N`，TCP 距抓取预位目标 `94.48 mm`。在 `t=2.966 s` 工件偏航为 `+30.15°`。代码核查发现空爪转运也跳过机器人与工件的碰撞检查。 |
| 3 | `t=5.500s pads_N=[0. 0.] tcp_error_mm=29.71 disk_shift_mm=[-2.63 3.45 9.82]` | 修正空爪漏检并加密路径后，`t=4.060 s` 到达抓取预位阶段末端，工件偏航仍约 `0.00°`，实测 TCP 残差为 `30.61 mm`。抓取下探中，`t=4.780 s` 首次记录到超过 `0.1 N` 的工具与工件接触，`fin_band_t6_s3 / vpad_positive_4` 为 `9.79 N`。下探结束 `t=4.860 s` 工件倾角为 `15.83°`，TCP 残差为 `30.98 mm`。随后闭合未形成双垫夹持。 |

第 3 轮在已采样动作段的底盘位移为 **0.00 mm**，右臂相对停放目标的最大关节偏差为 **0.00252 rad**，实测升降台总倾角峰值为 **29.9693°**，现有上游审计的非预期工装接触峰值为 **0.0 N**。抓取中的单垫与工件接触另行记录，其数值见上表。右臂偏差和倾角峰值来自逐帧 JSONL。

预位时工件未转动且 TCP 已有约 31 mm 残差，本次证据将未通过点定位到抓取预位及下探跟踪。具体是哪项模型状态或执行控制量造成残差，尚未定位。三轮均未到达抬升结束、持件转运或转台首段下探。实际 25.7° 持件转向、双垫连续保持和销顶净空没有可验收数值。原先掉爪发生在转运途中或首段下探的疑问仍未重现。

- [总原始日志](../../logs/overnight_gate_trace.log)
- [复现脚本](../../logs/run_overnight_gate.sh)
- [第 1 轮原始日志与源文件快照](../../logs/overnight_gate_round_1/)
- [第 2 轮逐帧轨迹](../../logs/overnight_gate_round_2/trajectory.jsonl)
- [第 3 轮逐帧轨迹](../../logs/overnight_gate_round_3/trajectory.jsonl)

总日志记录每轮完整命令、上游 SHA、源文件快照校验值与进程退出码。同步控制周期保持 **40 ms**，第 3 轮将转运路点间距上限从 **0.05 rad** 收紧到 **0.02 rad**，该轮因此是更慢的接近测试，没有把它用作等总时长的控制周期对照。

## 3. 接线与防泄露证据

Stage A 实现及静态接线如下，可用 `rg -n 'held_state|goal FK error|execute_synchronized|_place_payload|lock_lifter' examples/tabletop_s2 src/cap_harness/tabletop_s2` 复核。

- [Gate](../../examples/tabletop_s2/fixed_robot_gate.py) 用上游 `held_state()` 判断夹持，并记录两侧垫力。持件 IK 在锁定升降台的状态下求解，锁姿无解时允许独立求完整 10-DoF 解。执行前对完整关节向量做 FK 比对。持件路径未在三轮整机验证中执行。
- [RRT](../../examples/tabletop_s2/transit_planner.py) 在临时 `MjData` 中按候选 TCP 重算负载的刚体位姿。已补充空爪转运对机器人与工件的接触检查。
- [adapter](../../src/cap_harness/tabletop_s2/adapter.py) 使用原 40 ms 命令周期。诊断可按 2 ms Plant 调度采样。夹爪停滞判定等待下发的 ramp 结束，并要求已有完整的停滞观测窗。

Stage B 未启动，因此驱动迁移至 `src/` 的证据、观测防泄露审计和新增防泄露单测均未交付。Gate 的仿真真值诊断未向模型暴露。

## 4. 上游判分、pytest 与 Dev 集

Stage B 未解锁。转台角误差 `±0.29°` 与官方表格的采样口径差异仍待复核。没有修改上游 evaluator、场景或判分阈值。

Stage A 最终回归运行 `PYTHONDONTWRITEBYTECODE=1 third_party/Fenglong_EdenSim/.venv-tabletop/bin/python -m pytest -q tests/test_tabletop_s2.py`，结果为 **6 passed in 52.25s**，包含新增的负载扫掠碰撞回归。全仓 pytest 属于 Stage B，本次未执行。 [最终 pytest 原始日志](../../logs/overnight_stage_a_pytest_final.log)

12 例 Dev 布局和 `dev_smoke_4` 清单均未生成。

## 5. Stage C 摸底战报

Stage C 未启动。模型和端点均未调用，模型调用总数 **0**，无 Stage C 耗时、版本、分阶段得分或策略失败归因。未运行正式评测集，也未运行任何 Stage C 场景。

## 6. 最佳策略与日志路径

没有生成策略，`runs/overnight_tabletop_s2_dev_smoke/` 未由本次作业创建。晨检可从 [第 3 轮控制台原始日志](../../logs/overnight_gate_round_3/raw.log) 和 [第 3 轮逐帧轨迹](../../logs/overnight_gate_round_3/trajectory.jsonl) 对照抓取预位收敛、首个单侧接触及闭合后的双垫力读数。

## 晨检复核 · 预抓残差归因

从第 3 轮已保存的脚本与参数干净重放。在 `t=4.060 s`，重放的十个实测关节与原始轨迹逐项一致。原始 JSONL 只有 TCP 残差标量，下面的实测 site 坐标来自该重放。坐标单位为米，残差单位为毫米。

| 量 | XYZ | 到目标的误差 |
| --- | --- | ---: |
| 预抓目标 TCP | `[0.52776351, -0.04534009, 0.88097239]` | 0 |
| 目标关节 FK，使用规划起点的未受控关节 | `[0.52777194, -0.04532841, 0.88096473]` | 0.016 |
| 目标关节 FK，使用转运结束的未受控关节 | `[0.52426974, -0.07628722, 0.88264509]` | 31.189 |
| 实测全关节 FK | `[0.52470316, -0.07578028, 0.88228388]` | 30.622 |
| 仿真实测 `pneumatic_grasp_tcp` site | `[0.52468122, -0.07576560, 0.88226451]` | 30.609 |

十个受控关节的最大跟踪误差为 `0.00360369 rad`。腰轴在规划起点为 `-0.06376158 rad`，结束时为 `+0.00010159 rad`。腰轴回稳期间，冻结在 IK 种子中的腰轴状态失效。仿真 site 与实测全关节 FK 的差距约为 `0.033 mm`。Gate 和 IK 都使用 `pneumatic_grasp_tcp`。

补上右臂停放后的腰轴就绪检查后，同一预抓位的实测残差降为 `0.050 mm`。双垫力为 `[41.78, 40.14] N`，实测抬升 `133.98 mm`。首次晨检复验仍未通过整机验收。持件转运末端转向 `-25.73°`，转运中的倾角峰值为 `17.90°`。转台上方首段下探的首个审计误碰出现在 `t=10.230 s`，由夹爪外壳 `pgc_envelope_0` 接触主轴立柱 `spindle_upright`，峰值 `253.90 N`，工件持续双垫夹持。

[确定性重放日志](../../logs/pregrasp_tcp_audit/replay.log) · [重放脚本](../../logs/pregrasp_tcp_audit/replay.py) · [晨检复验 1 原始日志](../../logs/pregrasp_tcp_audit/verification_1/raw.log)

## Stage C 重启后的实际结果

- 基建提交 `715c828`，驱动提交 `2b8f7d9`。全仓回归 745 通过、1 跳过。Gate 复验通过，抬升 134.03 mm，转向 −25.72°，销顶净空 71.41 mm，升降台峰值 29.55°，误碰 0.0 N。 [pytest 日志第 18 行](../../logs/stage_c_repair/pytest_final.log#L18) · [Gate 日志第 18 行](../../logs/stage_c_repair/gate_final.log#L18)
- Stage C 在北京时间 11:28 启动，只使用 `dev_smoke_4`。`v01` 和 `v02` 各完成 4 例，所有案例均未完成抓取并抬升，严格全流程均为 0/4。未运行正式测试集。 [逐事件日志](../../runs/auto_tabletop_s2_dev_smoke/campaign-20261210T032811133620Z/gen_log.jsonl)
- `v03` 第 24 次模型请求超时。第 25 次请求于北京时间 12:29:14 发起，达到调用额度。北京时间 12:31 核验时，原驱动和模型请求进程均已不在，缺少第 25 次回复与 `final_summary.json`。退出原因无终态证据，`v03` 未产生可评测程序，`v04` 未启动。 [中断前最后一条日志](../../logs/stage_c_repair/stage_c_console.log#L68)
- `v01` 的首例调用 `go_home` 时返回右臂无 Home 关节配置。`v02` 首例有多次点云无法从分割结果取得有效深度，相关错误码未纳入模型反馈白名单。两版策略和原始轨迹均保留。 [v01 策略](../../runs/auto_tabletop_s2_dev_smoke/campaign-20261210T032811133620Z/v01/v01.py) · [v02 策略](../../runs/auto_tabletop_s2_dev_smoke/campaign-20261210T032811133620Z/v02/v02.py)

| 版本 | 案例 | 抓抬 | 转台 | 重抓 | 插轴 | 严格全流程 |
| --- | --- | --- | --- | --- | --- | --- |
| v01 | 0 | 未通过 | 未通过 | 未通过 | 未通过 | 未通过 |
| v01 | 1 | 未通过 | 未通过 | 未通过 | 未通过 | 未通过 |
| v01 | 2 | 未通过 | 未通过 | 未通过 | 未通过 | 未通过 |
| v01 | 3 | 未通过 | 未通过 | 未通过 | 未通过 | 未通过 |
| v02 | 0 | 未通过 | 未通过 | 未通过 | 未通过 | 未通过 |
| v02 | 1 | 未通过 | 未通过 | 未通过 | 未通过 | 未通过 |
| v02 | 2 | 未通过 | 未通过 | 未通过 | 未通过 | 未通过 |
| v02 | 3 | 未通过 | 未通过 | 未通过 | 未通过 | 未通过 |
