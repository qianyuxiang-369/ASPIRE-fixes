# Tabletop S2 多次抓取联合规划与柔顺执行（v9 冻结回归报告）

**最终冻结快照（`v9`）在官方 `fixed_robot_v7_12` 全 36 局严格评测中通过 10/36（27.78%），较 `v5` 基线（7/36，19.44%）净增 +3 局且对原 7 局零退化。** 全 36 局均满足底盘移动 0 mm、躯干俯仰 ≤ 30°（实测峰值 29.576°）、右臂停放及 **0.0000 N** 非预期工装接触审计。实际执行物理动作的局数从 11 局提升至 **18 局**，M1/M2/M3/M4 里程碑分别提升至 **18 / 13 / 12 / 11**；并在 `seed=0 case=5` 上首次在 MuJoCo 严格环境中物理打通「首次抓取 → 桌面中转 +45° → 柔顺调平稳定释放 → 视觉复定位 → 二次抓取称重确认」（0.00 N 接触）。

> 本文严格区分四类验证层级：代码实现、292/292 单元测试、定点 MuJoCo 物理复测、以及固定源码 36 局正式严格评分（仅以 `v9` 正式批次 `evaluation/success_diagnostics.json` 中的 `strict_score` 计入总分，不混拼其他批次结果）。

---

## 一、修改文件清单

相对 `v5` 基线（`8525c64e`），本阶段开发涉及的核心文件如下（`third_party/Fenglong_EdenSim` 保持 `1be936f` 无任何修改）：

| 文件 | 类型 | 主要变更 |
| --- | --- | --- |
| [`src/cap_harness/tabletop_s2/branch_ik.py`](../../src/cap_harness/tabletop_s2/branch_ik.py) | 新增（v7 引入） | 多初值/多肘部构型 10-DoF 分支 IK 求解器 `BranchIK` |
| [`src/cap_harness/tabletop_s2/assembly_planning.py`](../../src/cap_harness/tabletop_s2/assembly_planning.py) | 修改 | 扩展多阶段联合规划：`_alternate_grips`（纯水平优先）、`_seeded_regrasps`（0°/6°/12° + 间隙预检）、`_desk_spots`（避让躯干与工装的偏移桌面点位）、`_switch_poses`/`_regrasp_switch`（转台后桌面换面）、`plan_desk_turn` 关节余量预筛与 150 mm 转移高度重试、`_rotary_route` 与 `plan_transfer` 条件化耦合 10-DoF 重试 |
| [`src/cap_harness/tabletop_s2/force_assembly.py`](../../src/cap_harness/tabletop_s2/force_assembly.py) | 修改 | `place_on_desk` 新增腕部力矩驱动 RCC 柔顺调平（≤ 3.0°）与横向柔顺（≤ 3.5 mm），保持 10 N 轴向、5 N 横向、≤ 2.5 mm 间隙与 5 帧连续支撑门控；`_rotary_unwind_deg` 覆盖负余隙/浅余隙转台偏心销回转补偿；`confirm_support` 新增滞后横向预载释放 |
| [`src/cap_harness/tabletop_s2/transit_planner.py`](../../src/cap_harness/tabletop_s2/transit_planner.py) | 修改 | 持件观测场景下新增工件侧壁 11 mm 自遮挡掩码（严格限定 `local_z > -0.0115 m`，保护底面桌面/工装点云）；新增 `last_collision_cause` 与 `densify` 细粒度碰撞归因 |
| [`src/cap_harness/tabletop_s2/drivers.py`](../../src/cap_harness/tabletop_s2/drivers.py) | 修改 | `_measured_start` 容忍 ≤ 4 mrad 升降机构重力微垂（29.50°–29.73°，远低于 30° 硬限）并均匀投影回 29.50° 指令上限后双向校验碰撞；新增 `prefer_coupled_transfer` 与 `planning_timeout_s` 属性 |
| [`src/cap_harness/tabletop_s2/rotary_vision.py`](../../src/cap_harness/tabletop_s2/rotary_vision.py) | 修改 | 稀疏偏心销点云补全与定位优化（修复 `seed=2 case=7` `rotary eccentric pin unresolved`） |
| [`src/cap_harness/tabletop_s2/rotary_planner.py`](../../src/cap_harness/tabletop_s2/rotary_planner.py) | 修改 | `_Preview` 支持 `pregrasp_seed` 分支种子传递，保持 `max_steps = 180` 过滤长绕行桌下风险轨迹 |
| [`examples/tabletop_s2/assembly.py`](../../examples/tabletop_s2/assembly.py) | 修改 | 接入 `pregrasp_seed`、转台后 `desk_switch` 执行分支、`desk_release` 下降前基于举升后手中位姿自动调平工件，以及退回转移位后优先携带 `desk_prior` 复定位 |
| [`tests/test_tabletop_s2_primitives.py`](../../tests/test_tabletop_s2_primitives.py) | 修改 | 新增 23 项单元测试（总计 292 项），覆盖侧壁自遮挡、重力微垂投影、中转 RCC 调平、支撑确认横向泄载、偏移中转点位与分支 IK 约束 |
| [`validation-artifacts/s2-primitives/v8_diag/diagnose_18.py`](../../validation-artifacts/s2-primitives/v8_diag/diagnose_18.py) | 新增（离线诊断） | 对 `v5` 全部 18 局 `no_downstream_regrasp_ik` 样本执行离线联合可达性分析并导出 JSON/CSV |
| [`docs/tabletop_s2.md`](../../docs/tabletop_s2.md) | 修改 | 更新多抓规划、中转调平、支撑泄载、自遮挡与 `v9` 回归结果说明 |

---

## 二、新增与改进的 L3 原语能力

13 个 Phase 2 核心原语接口均保持在 `CapApi` 与 `ToolRegistry` 中模块化注册，L3 负责复用能力，L2（[`examples/tabletop_s2/assembly.py`](../../examples/tabletop_s2/assembly.py)）负责阶段编排与异常恢复：

1. **分支 IK 与多策略复夹筛选（`branch_ik.py` + `compute_grasp_candidates` / `plan_rotary_regrasp`）**
   - 三级复夹策略按代价与风险依次递进：默认直连 `_screen_grips` → 同平面多肘构型 `_alternate_grips` → 反向分支种子 `_seeded_regrasps`（0° 水平优先，仅无解时回退 6°/12°，先做 `GripperClearance.clear` 与 `clear_spindle` 预检再计预算） → 转台后桌面换面 `_regrasp_switch`。
   - 离线与定点对比确认：将 6°/12° 倾斜复夹置于水平 `_seeded_regrasps` 之后，避免了手腕相机支架 `wrist_cam_mount_26` 在主轴视觉伺服时下垂擦碰桌面（`seed=0 case=6` 由此从 166.32 N 降至 0.00 N 并通过 M4）。
2. **多次抓取联合规划（`plan_desk_turn` / `plan_rotary_placement` / `plan_rotary_regrasp`）**
   - 详见第三节。
3. **带柔顺调平的桌面中转放置（`place_on_desk`）**
   - 下降前由 `assembly.py` 依据举升后 `estimate_in_hand_pose` 的实测 `tcp_from_part` 预先将工件调平；接触过程中若在 2.5–6.5 mm 余隙发生单边触碰且垂直腕力矩 $\|\tau_\perp\| > 0.015\text{ N}\cdot\text{m}$，启动有界 RCC 柔顺调平（累计 ≤ 3.0°，最多 90 个 10 ms 周期）和横向柔顺（≤ 3.5 mm），同时严守 10 N 轴向、5 N 横向、≤ 2.5 mm 余隙及连续 5 帧支撑确认后方可开爪；平触高悬则直接 `early_contact` 保夹退出。
4. **转台偏心销角度回转与支撑泄载（`force_guided_rotary_seat`）**
   - `_rotary_unwind_deg` 针对浅余隙（> 1.2 mm）、近贴合（0–1.2 mm）和负余隙加载面分段执行有界角度修正，将 `seed=0 case=11`（+0.295° → +0.241°）和 `seed=2 case=11`（+0.581° → +0.015°）双双压入 ±0.2901° 严格窗口内。
   - 在 `confirm_support` 阶段，仅当连续 15 周期已有 ≥ 1.0 N 轴向支撑但横向预载滞留在 2.5–7.5 N 时，执行小幅横向泄载，不扰动正常低横向力落座样本的偏心销角度。
5. **持件感知防误报与运动学鲁棒性（`TransitPlanner` / `FixedRobotDrivers` / `rotary_vision.py`）**
   - 持件点云自遮挡对工件侧壁（`local_z > -0.0115 m`）扩展至 11 mm，消除立体噪声导致的 `lift` 误判（解除 `seed=2 case=8` 与 `seed=1 case=6` 的举升阻断），同时严格保留底面 6 mm 掩码与桌下阴影盒（`table_z - 45 mm`）。
   - `_measured_start` 修正升降机构重力微垂（≤ 4 mrad，如 `seed=2 case=9` 实测 29.521°），消除 `grasp` 启动误拒。
   - `rotary_vision.py` 修复稀疏点云下的转台偏心销识别，解除 `seed=2 case=7` 感知失败。

---

## 三、多次抓取联合规划算法说明

针对官方固定底盘约束下的全流程（`桌面 → 转台 B1/B2 → 主轴 B1`），规划器采用四层分层联合搜索：

1. **第一层（低成本几何与下游端点预筛 `_downstream`）**
   - 首先对转台 B1（183.1216°）与 B2（151.1216°）筛查「同一抓姿直连转台复夹 + 主轴 B1 入口」的直接解（`direct`）。
   - 若无直接解，依次尝试同平面多肘分支解（`alternate`）与转台后桌面换面可行解（`desk_switch`：利用空出的桌面点位在宽面扇区 1 与扇区 2 间切换）。
   - 不因默认单一 IK 初值失败就提前放弃具有合法多抓路径的布局。
2. **第二层（首抓与转台交付候选联合搜索 `compute_grasp_candidates` / `plan_desk_turn`）**
   - 直接路径优先使用锁定升降机构的 160 mm 转移高度，失败时对最多 6 个已举升构型重试 120 / 90 mm；首次初筛刻意关闭耦合 10-DoF 重试，保证选出的首抓在经历真实 1–2° 夹持滑移后仍保有充裕关节余量（定点实验证明开启初筛耦合会抢走窄余量抓姿导致 `seed=2 case=11` 举升后失败）。
   - 若直接首抓无解，调用 `plan_desk_turn` 搜索「首抓 → 桌面中转（先原位适度旋转，再试偏移桌面点位 `_desk_spots`，距转台 ≥ 135 mm、距主轴 ≥ 175 mm） → 开爪撤回 → 第二抓 → 转台交付」完整预演；在进入昂贵 RRT 前先预筛 `seat`/`above_pins` 关节余量与 `transfer` 端点，支持 150 mm 转移高度回退及第二抓交付耦合 10-DoF 重试。
3. **第三层（完整碰撞与步数预算预演 `_Preview`）**
   - 保持 `_Preview.max_steps = 180`（执行侧 `max_steps = 280`），主动淘汰超过 180 步的大幅绕行 RRT（`v8` 对照证明放宽至 360 步会接受 187–244 步绕行桌下的路径，在 `0/3`、`1/4` 上引发 221 N 接触）。
   - 转台复夹阶段由 `plan_rotary_regrasp` 按 `direct → alternate → seeded (0° → 6°/12°) → desk_switch` 顺序生成并与主轴 B1 入口联合预演。
4. **第四层（闭环感知反馈与重规划 `examples/tabletop_s2/assembly.py`）**
   - 每次举升后均执行 `verify_grasp` 去皮称重与 `estimate_in_hand_pose` 重估手中位姿，再调用 `plan_rotary_placement`（允许耦合 10-DoF 救援关节余量不足）或 `plan_spindle_insertion`；每次桌面中转释放后强制重新视觉定位并重算下一抓路径，绝不盲目复用预测位姿。

---

## 四、18 个 `v5` 联合 IK 失败样本逐局离线诊断

使用 [`diagnose_18.py`](../../validation-artifacts/s2-primitives/v8_diag/diagnose_18.py) 基于 `v5` 公开观测位姿对全部 18 局 `no_downstream_regrasp_ik` 样本做了系统分解（原始数据见 [`diagnose_18.csv`](../../validation-artifacts/s2-primitives/v8_diag/diagnose_18.csv) 与 [`diagnose_18.json`](../../validation-artifacts/s2-primitives/v8_diag/diagnose_18.json)）：

- **根因结论**：主轴 B1 插入必须使用宽面扇区 2（176.88° ± 20°），而这 18 局的转台停角大多落在 `[+63°, +180°]` 或 `[-178°, -120°]` 区间，使工件落座转台后扇区 2 转向机械臂难达侧，仅扇区 1（-3.12° ± 20°）易于抓取。
- **分类统计**：
  1. **3 局存在转台直接多分支复夹解（`alternate`）**：`s1 c3`（B1 水平多分支 7 解，倾斜 24 解）、`s1 c5`（B1 水平 4 解，倾斜 16 解）、`s2 c3`（B1 水平 8 解，倾斜 24 解；B2 水平 2 解）。其中 `s1 c3` 在 `v9` 已推进至 **M1+M2**，`s2 c3` 已推进至 **M1+M2+M3**！
  2. **1 局支持直接首抓 + 转台后桌面换面（Path C）**：`s2 c8`（初始直连交付 33 解，B2 `desk_switch` 可行；`v9` 已推进至 **M1**）。
  3. **14 局属于典型 Path D（需首抓前桌面中转 + 转台后桌面换面）**：其余 14 局 `init_pick_ok = 45`、`init_deliv_ok = 35–45`、`init_direct_ok = 0`，且全部 14 局在扩展宽面点位下均具备 `broad_desk_switch = True` 的端点解；它们在当前受限桌面中转预览预算与 180 步 RRT 约束下尚未连通端到端完整无碰轨迹（在 `v8` 放宽步数时 `s1 c10` 曾成功规划并物理完成 `-77.6°` 偏移桌面中转与释放）。

| 种子 | 布局 | 转台角 | 主轴角 | 主轴B1(默认/多分支) | B1复夹(默认/多分支) | B1联合(默认/多分支/倾斜) | B2联合(默认/多分支/倾斜) | 首抓可达 | 交付可达 | 直连可达 | 诊断模式 | `v9` 实际进展 |
| ---: | ---: | ---: | ---: | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 0 | 2 | 91.61° | -61.28° | 6 / 9 | 7 / 9 | 0 / 0 / 0 | 0 / 0 / 0 | 45 | 45 | 0 | Path D (`desk_switch`) | `desk_plan` |
| 0 | 4 | -175.88° | -59.64° | 6 / 9 | 1 / 2 | 0 / 0 / 0 | 0 / 0 / 0 | 45 | 45 | 0 | Path D (`desk_switch`) | `desk_plan` |
| 0 | 7 | -160.34° | -51.54° | 2 / 9 | 0 / 1 | 0 / 0 / 3 | 0 / 0 / 0 | 45 | 35 | 0 | Path D / 倾斜3解 | `desk_plan` |
| 0 | 10 | 154.82° | -49.45° | 3 / 9 | 8 / 9 | 0 / 0 / 0 | 0 / 0 / 0 | 45 | 45 | 0 | Path D (`desk_switch`) | `desk_plan` |
| 1 | 0 | -161.13° | -51.10° | 4 / 9 | 0 / 1 | 0 / 0 / 2 | 0 / 0 / 0 | 45 | 38 | 0 | Path D / 倾斜2解 | `desk_plan` |
| 1 | 1 | 135.21° | -60.05° | 5 / 7 | 9 / 9 | 0 / 0 / 0 | 0 / 0 / 0 | 45 | 42 | 0 | Path D (`desk_switch`) | `desk_plan` |
| 1 | 2 | -178.16° | -62.15° | 6 / 9 | 2 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 45 | 45 | 0 | Path D (`desk_switch`) | `desk_plan` |
| 1 | 3 | -123.01° | -56.49° | 6 / 9 | 1 / 7 | 1 / 7 / 24 | 0 / 1 / 3 | 45 | 35 | 35 | 多分支直连 (`alternate`) | **M1+M2** (`regrasp_plan`) |
| 1 | 5 | -136.89° | -54.15° | 2 / 9 | 0 / 4 | 0 / 4 / 16 | 0 / 0 / 0 | 45 | 21 | 21 | 多分支直连 (`alternate`) | `desk_plan` |
| 1 | 7 | 63.11° | -52.00° | 2 / 9 | 4 / 9 | 0 / 0 / 0 | 0 / 0 / 0 | 45 | 45 | 0 | Path D (`desk_switch`) | `desk_plan` |
| 1 | 9 | 123.77° | -56.56° | 4 / 9 | 9 / 9 | 0 / 0 / 0 | 0 / 0 / 0 | 45 | 39 | 0 | Path D (`desk_switch`) | `desk_plan` |
| 1 | 10 | 124.26° | -50.05° | 3 / 9 | 9 / 9 | 0 / 0 / 0 | 0 / 0 / 0 | 45 | 36 | 0 | Path D (`desk_switch`) | `desk_plan` |
| 2 | 3 | -120.44° | -56.42° | 6 / 9 | 1 / 8 | 1 / 8 / 24 | 0 / 2 / 6 | 45 | 40 | 40 | 多分支直连 (`alternate`) | **M1+M2+M3** (`above_pins`) |
| 2 | 4 | 153.52° | -60.17° | 6 / 8 | 7 / 8 | 0 / 0 / 0 | 0 / 0 / 0 | 45 | 45 | 0 | Path D (`desk_switch`) | `desk_plan` |
| 2 | 5 | 79.03° | -54.13° | 2 / 9 | 6 / 9 | 0 / 0 / 0 | 0 / 0 / 0 | 45 | 45 | 0 | Path D (`desk_switch`) | `desk_plan` |
| 2 | 6 | 142.52° | -54.83° | 2 / 9 | 9 / 9 | 0 / 0 / 0 | 0 / 0 / 0 | 45 | 39 | 0 | Path D (`desk_switch`) | `desk_plan` |
| 2 | 8 | -156.48° | -57.71° | 2 / 9 | 0 / 0 | 0 / 0 / 3 | 0 / 0 / 0 | 45 | 33 | 33 | Path C (`desk_switch`) | **M1** (`rotary_plan`) |
| 2 | 10 | 64.72° | -50.51° | 3 / 9 | 4 / 9 | 0 / 0 / 0 | 0 / 0 / 0 | 45 | 45 | 0 | Path D (`desk_switch`) | `desk_plan` |

---

## 五、单元测试结果

冻结源码后运行完整相关单元测试集：

```bash
third_party/Fenglong_EdenSim/.venv-tabletop/bin/python -m pytest -q \
    tests/test_tabletop_s2*.py tests/test_runtime.py tests/test_api.py tests/test_examples.py
```

- **结果**：**292 passed, 0 failed**（耗时 94.19s，日志保存于 [`pytest-v9-clean.log`](../../validation-artifacts/s2-primitives/v8_diag/pytest-v9-clean.log)），较 `v5` 的 269 项净增 23 项。
- 单元测试验证接口契约、自遮挡几何、重力微垂投影、力矩柔顺逻辑、支撑泄载、多分支与碰撞检查、异常保夹退出等逻辑，**不替代物理仿真与严格评分**。

---

## 六、定点 MuJoCo 物理仿真验证（不计入 36 局总分）

在冻结 `v9` 前，针对关键问题完成了多轮定点物理验证：

1. **桌面中转物理打通（`seed=0 case=5`）**：在独立复测和正式 `v9` 中均稳定完成：初始角 `101.20°` → 首次抓取举升称重 `5.709 N` → 原位 `+45°` 转移并自动调平 → `place_on_desk` 柔顺下降至 `gap=1.086 mm, axial=2.150 N, lateral=0.910 N` 连续 5 帧确认后释放（`0.00 N` 接触） → 公开 RGB-D 复定位至 `146.83°` → 重新规划第二抓并夹持离桌称重确认 `5.345 N`（vs 标称 `5.396 N`，`0.00 N` 接触），随后在第二抓 `lift` 处触发 `obs_robot` 碰撞保护安全停机。
2. **接触安全回归根因验证（`v8 → v9` 对照）**：
   - 将 `_Preview.max_steps` 恢复至 180、将耦合 10-DoF 重试撤出首次初筛后，定点 6 局复测确认 `0/3`（`221.23 N → 0.00 N, strict=1`）、`1/4`（`221.03 N → 0.00 N, strict=1`）、`2/11`（`transfer_infeasible → strict=1, 0.00 N`）全部恢复。
   - 撤除 `_alternate_grips` 中抢跑水平解的 6°/12° 倾斜复夹后，`0/6` 从 `166.32 N` 恢复至 **`0.00 N`** 并完成 M4（`M=1001`）。
3. **并发 RRT 负载差异观察（`seed=2 case=9`）**：在 6 并发定点验证中，`seed=2 case=9` 依靠重力微垂投影与支撑横向泄载完整通过 **M1–M4 严格评分（`1149 steps, strict=1, 0.00 N`）**；在正式 12 并发 `v9` 回归中推进至 **M1–M3（`717 steps, clock=-0.151°, 0.00 N`）** 后因主轴转移 RRT 超过 180 步预算停止于 `spindle_plan: transfer_infeasible`。正式成绩严格以 `v9` 10/36 为准，不混用定点成绩。

---

## 七、最终冻结快照与 36 局严格回归汇总

- **评测套件**：`fixed_robot_v7_12`（布局 0–11 × seed 0, 1, 2 = 36 局），`Fenglong_EdenSim` `1be936f`，`rm2` 真实传感器扰动、硬桌面、2 ms 固定底盘审计。
- **最终固定源码 SHA-256**：`b8e86ad3c4b11ae060cf95400beb9c26883456e9b9b429d7cd2bcf6adbe3bf2f`（3 个 seed 完全一致）
- **最终固定策略 SHA-256**：`0202be29e207ffd051cc8b54d583822305dd1caf87b2f31207781d47b575bd6f`（3 个 seed 完全一致）
- **完整产物目录**：[`validation-artifacts/s2-primitives/v9/`](../../validation-artifacts/s2-primitives/v9/)（含 `summary.json`、`audit.json`、`episodes.csv`、`episodes.json`、`full/`）

### 按 Seed 汇总

| 种子 | 实际运动局数 | M1 举升 | M2 转台 | M3 复夹 | M4 主轴 | 策略报成功 | 严格通过 | 严格通过布局 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 8 | 8 | 5 | 5 | 6 | 6 | **5/12** | 0、1、3、8、11 |
| 1 | 4 | 4 | 3 | 2 | 2 | 1 | **2/12** | 4、8 |
| 2 | 6 | 6 | 5 | 5 | 3 | 3 | **3/12** | 0、1、11 |
| **合计 (`v9`)** | **18** | **18** | **13** | **12** | **11** | **10** | **10/36 (27.78%)** | — |
| 基线 (`v5`) | 11 | 11 | 7 | 7 | 9 | 9 | 7/36 (19.44%) | — |
| **相对 `v5` 变化** | **+7** | **+7** | **+6** | **+5** | **+2** | **+1** | **+3 (+8.34 pp)** | 新增 `0/11`、`1/4`、`2/11`，**0 退化** |

### 历史全布局严格回归演进

| 批次 | 源码摘要 | 实际运动 | M1 | M2 | M3 | M4 | 严格通过 | 最大误碰 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3/matrix` | `e7571722` | 13 | 13 | 6 | 6 | 7 | 4/36 (11.11%) | — |
| `v4/full` | `68ffcfda` | 11 | 11 | 7 | 7 | 8 | 6/36 (16.67%) | 0.0 N |
| `v5/full`（基线） | `8525c64e` | 11 | 11 | 7 | 7 | 9 | 7/36 (19.44%) | 0.0 N |
| **`v9/full`（本轮冻结）** | **`b8e86ad3`** | **18** | **18** | **13** | **12** | **11** | **10/36 (27.78%)** | **0.0 N** |

---

## 八、完整 36 局逐局明细表

`M1–M4` 按顺序表示 `pick_lift_ok`、`rotary`、`regrasp_lift_ok`、`spindle`（1 为通过）。转台角误差为审计保留末次采样（供参考，严格判定以连续静止窗口为准）。

| 种子 | 布局 | 步数 | M1–M4 | 中转释放 | 绕销指令 | 转台角误差 | 策略 | 严格 | 接触力 | 停止阶段 / 原因 | 对比 `v5` |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: | --- | --- |
| 0 | 0 | 1358 | 1111 | 0 | 0.000° | -0.231° | 通过 | **通过** | 0.00 N | — | 保持 |
| 0 | 1 | 1167 | 1111 | 0 | 0.000° | -0.196° | 通过 | **通过** | 0.00 N | — | 保持 |
| 0 | 2 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path` | 持平 |
| 0 | 3 | 1304 | 1111 | 0 | 0.000° | -0.088° | 通过 | **通过** | 0.00 N | — | 保持 |
| 0 | 4 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path` | 持平 |
| 0 | 5 | 490 | 1000 | **1** | — | — | 失败 | 失败 | 0.00 N | `lift` / 2nd lift collision (`obs_robot`) | **+M1 +物理中转** |
| 0 | 6 | 1175 | 1001 | 0 | 0.000° | -0.364° | 通过 | 失败 | 0.00 N | 策略与严格不一致（转台最小角误差 0.474°） | **+M1 +M4** |
| 0 | 7 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path` | 持平 |
| 0 | 8 | 965 | 1111 | 0 | 0.000° | +0.268° | 通过 | **通过** | 0.00 N | — | 保持 |
| 0 | 9 | 839 | 1000 | 0 | +0.597° | +1.558° | 失败 | 失败 | 0.00 N | `breakaway` / 复夹离座失持（转台最小角误差 0.355°） | **+M1** |
| 0 | 10 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path` | 持平 |
| 0 | 11 | 1040 | 1111 | 0 | -0.180° | +0.241° | 通过 | **通过** | 0.00 N | — | **新增严格通过** |
| 1 | 0 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path` | 持平 |
| 1 | 1 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path` | 持平 |
| 1 | 2 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path` | 持平 |
| 1 | 3 | 936 | 1100 | 0 | 0.000° | -0.154° | 失败 | 失败 | 0.00 N | `regrasp_plan` / `no_joint_regrasp_insertion` | **+M1 +M2** |
| 1 | 4 | 1214 | 1111 | 0 | 0.000° | -0.030° | 失败 | **通过** | 0.00 N | `spindle_verification` 视觉假阴性（物理严格通过） | **新增严格通过** |
| 1 | 5 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path` | 持平 |
| 1 | 6 | 472 | 1000 | 0 | 0.000° | — | 失败 | 失败 | 0.00 N | `rotary_contact` / `force_limit` | 推进至力控 |
| 1 | 7 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path` | 持平 |
| 1 | 8 | 1140 | 1111 | 0 | 0.000° | +0.095° | 通过 | **通过** | 0.00 N | — | 保持 |
| 1 | 9 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path` | 持平 |
| 1 | 10 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path` | 持平 |
| 1 | 11 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_pick_or_delivery_ik` | 持平 |
| 2 | 0 | 1072 | 1111 | 0 | +1.000° | -0.033° | 通过 | **通过** | 0.00 N | — | 保持 |
| 2 | 1 | 1075 | 1111 | 0 | 0.000° | -0.255° | 通过 | **通过** | 0.00 N | — | 保持 |
| 2 | 2 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_pick_or_delivery_ik` | 持平 |
| 2 | 3 | 943 | 1110 | 0 | 0.000° | -0.269° | 失败 | 失败 | 0.00 N | `above_pins` / Cartesian line collision (`under_desk`) | **+M1 +M2 +M3** |
| 2 | 4 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path` | 持平 |
| 2 | 5 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path` | 持平 |
| 2 | 6 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path` | 持平 |
| 2 | 7 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path`（偏心销感知已修复） | **感知修复** |
| 2 | 8 | 147 | 1000 | 0 | — | — | 失败 | 失败 | 0.00 N | `rotary_plan` / `transfer_infeasible` | **+M1** |
| 2 | 9 | 717 | 1110 | 0 | 0.000° | -0.151° | 失败 | 失败 | 0.00 N | `spindle_plan` / `transfer:step_budget_exceeded` | **+M2 +M3** |
| 2 | 10 | 0 | 0000 | 0 | — | — | 失败 | 失败 | 0.00 N | `desk_plan` / `no_desk_turn_path` | 持平 |
| 2 | 11 | 1065 | 1111 | 0 | -0.631° | +0.015° | 通过 | **通过** | 0.00 N | — | **新增严格通过** |

---

## 九、审计结果：`policy_ok` 差异、约束与接触统计

1. **`policy_ok` 与 `strict_score` 差异（共 2 局）**：
   - `seed=0 case=6`（假阳性：`policy_ok=True, strict_score=False`）：M1 与 M4 均成立，转台 45 帧静止支撑采样中最小绝对角误差为 `0.474°`（略超 `±0.2901°` 严格窗口），未通过严格 M2/M3。
   - `seed=1 case=4`（假阴性：`policy_ok=False, strict_score=True`）：M1–M4 全部严格通过（转台角误差 `-0.030°`，接触 `0.00 N`），仅最终 `verify_seating("spindle")` 在主轴正面视角返回 `casting_not_found_on_fixture`。
   - 原 `v5` 两局布局 11 假阳性已全部消除。
2. **实际执行动作局数**：**18 / 36**（较 `v5` 的 11 局增加 +7 局；运动前安全退出的局数由 25 局降至 18 局）。
3. **非预期工装接触力统计**：全 36 局峰值 **`0.0000 N`**（中位数 0.0 N，36/36 `contact_ok=True`）。
4. **底盘 / 躯干 / 右臂审计**：
   - `constraint_failures: []`（36/36 全部通过）
   - `max_base_move_mm`: `0.0000 mm`
   - `max_lifter_pitch_deg`: `29.576°`（严格 ≤ 30.0°）
   - `max_right_park_max_error_rad`: `0.00078 rad`
   - 动作步数均在 1500 步预算内（最大 1358 步）。

---

## 十、剩余 26 局严格失败原因分类

| 失败类别 | 局数 | 代表样本 | 核心瓶颈 |
| --- | ---: | --- | --- |
| `desk_plan: no_desk_turn_path` | 16 | `0/2, 0/4, 0/7, 0/10, 1/0–2, 1/5, 1/7, 1/9–10, 2/4–7, 2/10` | Path D 样本需两次中转/换面，在 180 步 RRT 与 8 次联合预览预算内难以一次性串联无碰路径 |
| `desk_plan: no_pick_or_delivery_ik` | 2 | `1/11, 2/2` | 首抓或交付端缺少满足关节余量与工装间隙的宽面抓姿 |
| 策略成功但转台角超窗 | 1 | `0/6` | 转台静止角误差 `0.474° > 0.2901°`（未触发足够绕销修正） |
| 桌面中转后第二抓举升碰撞 | 1 | `0/5` | 物理中转释放与第二抓离桌成功，但第二抓 `lift` 直线触发 `obs_robot` 自点云残余碰撞 |
| 转台落座角偏导致复夹失持 | 1 | `0/9` | 转台落座最小角误差 `0.355°`，复夹 `breakaway` 载荷异常保夹退出 |
| 转台后复夹联合规划无解 | 1 | `1/3` | 已过 M1+M2（`-0.154°`），多分支复夹至主轴入口段在 `above_pins` 间隙校验失败 |
| 转台力控超限保夹 | 1 | `1/6` | 已过 M1，转台下降偏心销阶段触发 `force_limit` 保夹退出 |
| 主轴进近直线碰桌下盒 | 1 | `2/3` | 已过 M1+M2+M3（`-0.269°`），多分支肘下构型从 `transfer` 到 `above_pins` 直线触及 `under_desk` |
| 举升后转台转移无解 | 1 | `2/8` | 已过 M1，手中重估后 `plan_rotary_placement` 未找到可行转移路径 |
| 主轴转移超 180 步预算 | 1 | `2/9` | 已过 M1+M2+M3（`-0.151°`），12 并发下主轴转移 RRT 超过 180 步预算（低并发下已验证可过 M4） |

---

## 十一、后续开发建议

1. **优先突破近在咫尺的 5 局已动样本（有望快速冲击 15/36）**：
   - **`seed=2 case=9`（M=1110）**：在 `plan_spindle_insertion` 主轴转移中增加路径平滑/多随机种子短 RRT 重试（保留 180 步上限与安全约束），消除 12 并发负载导致的偶发 `step_budget_exceeded`。
   - **`seed=0 case=5`（物理中转已过第二抓 `breakaway`）**：诊断第二抓 `lift` `seg 4/23 (obs_robot)` 的具体碰撞点与夹爪自遮挡关系，打通首例完整通过桌面中转的严格全流程样本。
   - **`seed=2 case=3`（M=1110）与 `seed=1 case=3`（M=1100）**：在 `_seeded_regrasps` 中将主轴 `above_pins` 肘部高度（避开 `under_desk`）加入种子排序，避免选中肘部下垂构型。
   - **`seed=0 case=6`（M=1001，转台角误差 `0.474°`）**：结合局部腕部点云对转台相对偏心销角做释放前闭环精测与有界绕销修正。
2. **攻克 14 局 Path D 多次换面问题（冲击 18–24/36）**：
   - 将当前「单次前中转 + 单次后换面」升级为真正的显式状态图搜索（`工件位姿 × 抓姿扇区 × 转移高度`），分离「桌面姿态调整」与「转台后桌面换面」的规划预算，并引入确定性中间过渡位姿以缩短 RRT 路径长度（降低 220–280 步长绕行导致的拒绝率）。
3. **消除 `seed=1 case=4` 主轴视觉复核假阴性**：
   - 在 `verify_seating("spindle")` 撤回重拍失败时，增加一次向主轴斜侧方无碰观测位的视线调整，提升公开视角一致性。
