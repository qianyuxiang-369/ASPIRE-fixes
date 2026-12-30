# 一次真正由 Code Agent 完成的双罐交换

这份案例回答三个问题。程序从哪里来，哪一版有效，以及拿掉大语言模型还能否重做。它来自第 8 批探索实验 K3r1，单独说明可行性。不同作者从零开始的成功率见[成组实验](README.md)。

## 输入与版本来源

作者得到的任务原文是

> Exchange the initial locations of the red and black cans. Use the left hand only. Keep the right arm stationary and avoid cabinet contact. Each moved can must be lifted at least 120 mm with opposing finger contacts. Finish with the hand open and clear, both cans upright within 5 degrees and stable on the cabinet for one second within 10 mm of their goals. Tool calibration: palm center (0, 0.05, 0.102) m in Link_hand_l, local X along the can axis and Y into the palm. The left hand supports coupled opening and closing.

ASPIRE 派发[仿真作者工作流](../../../../../.claude/skills/iterative-debugging/pyrobot-worker.md)，给出 SDK、可选算法说明、当前观测、预算和评分契约。GPT-6.1 Terra 使用 high 推理档，生成并提交完整程序。每次提交由本地仿真评测，开发集反馈返回原会话。模型不读取参考程序、文件系统或评测集。宿主在作者结束后比对应用程序 SHA-256 和模型提交的源文件字节。以下是事后整理的修订记录，均未作为作者提示。

| 版本 | 作者试验的改动 | 移动过手臂 | 有合格抬升 | 碰到柜体 | 整项通过 |
|---|---|---:|---:|---:|---:|
| v00 | 由观测确定暂存区域并生成完整路径 | 0 | 0 | 0 | 0 |
| v01 | 允许相邻阶段改变绕轴朝向，调整抬升高度 | 15 | 15 | 13 | 0 |
| v02 | 估计柜体范围并保护已经放好的罐子 | 5 | 5 | 0 | 3 |
| v03 | 调整估计的障碍物边界 | 9 | 9 | 0 | 5 |
| v04 | 进一步减少初始姿态上的阻挡 | 12 | 12 | 0 | 8 |
| v05 | 限制所有抓取朝向，尝试减少手部干扰 | 12 | 12 | 0 | 2 |
| **v06** | **只限制首次抓取朝向，保留后续选择** | **12** | **12** | **0** | **12** |
| v07 | 再次观测并检查放置，未确认时主动停止 | 12 | 12 | 0 | 0 |

每行 15 场，程序都正常结束。有合格抬升表示至少一个物体达到抬升条件。作者用时 34 分 57 秒，含工具执行。v07 的检查阻断了后续动作。仅凭这轮结果无法认定再次观测有害，需区分可见性、判断标准和实际抓取失败。选版器保留开发集表现最好的 [v06 原文](policies/K3r1.policy)。其对柜体、罐体和临时位置的估计仍带有作者自己的假设。通用规划器与任务评测器均未按这份策略调整物体位置或放宽碰撞条件。

选定版在后续检查中通过 12/15，历史回归 45/50，新增同分布盲测 42/50。初版在相同盲测中 0/50。未通过的 8 场都在手臂运动前停止，规划记录指向起始手指与估计障碍区域重叠。该诊断无法证明真实路径一定不可行。

## 无大语言模型回放

下面这条命令只创建本地仿真。在已安装的两个 PyRobot 虚拟环境和对应 SAM3 服务可用时，从 ASPIRE 根目录执行。服务地址需与本机一致。作者无需在线，分割仍需本地推理。

```bash
(
  p=reports/pyrobot/g1-swap/p7/p7.5/policies
  (cd "$p" && sha256sum -c sha256sum.txt) || exit 1
  export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  export CAP_HARNESS_SAM3_URL=http://127.0.0.1:8114
  export ASPIRE_PYROBOT_SAM3_REVISION=fe7ee27713631f19b359d79af1b14a02c454a9b4
  export ASPIRE_PYROBOT_VISION=1 ASPIRE_PYROBOT_FEEDBACK=1
  export ASPIRE_PYROBOT_PLANNING=1 ASPIRE_PYROBOT_TRAJECTORY=1
  .venv-pyrobot/bin/cap-harness run --benchmark pyrobot-sim --suite g1_swap \
    --task-id 3 --seed 893231674 --program "$p/K3r1.policy" \
    --output-root outputs/runs/replay-swap
)
```

实际复核用全新的临时 HOME、仅含 `/usr/bin:/bin` 的 PATH、无模型密钥和设备配置的独立进程。从当前检出目录执行这四份归档，无需模型 CLI。对照各自原始运行的 `episode/steps.jsonl`，四次 SHA-256 均相同。时间包含本机并行作业、仿真与录像成本。仿真时间不包含算法计算等待。

| 原文 | task-id | 工况 | 仿真时间 | 本次墙钟 | 红罐误差 | 黑罐误差 |
|---|---:|---:|---:|---:|---:|---:|
| [C2r1](policies/C2r1.policy) | 2 | 218504996 | 25 s | 67.15 s | 6.81 mm | 0.05 mm |
| [J2r1](policies/J2r1.policy) | 2 | 410614186 | 18 s | 76.77 s | 1.80 mm | 0.05 mm |
| [K2r2](policies/K2r2.policy) | 2 | 893231674 | 29 s | 62.28 s | 1.94 mm | 0.05 mm |
| [K3r1](policies/K3r1.policy) | 3 | 893231674 | 53 s | 87.30 s | 3.50 mm | 2.95 mm |

**以 K3r1 为例**，程序拍摄一次头部图像，调用两次文本分割和两次同帧点云计算。调用三次抓取候选生成和三次规划。SDK 记录 31 次读状态、3 次关节轨迹、15 次位姿运动、9 次手部控制。评测器在仿真时钟 10.584、27.544、44.582 秒依次记录红、黑、红达到抬升阈值，在 15.388、32.392、49.342 秒观察到支撑面上的释放。时钟包含初始物理稳定时间。红、黑罐最高合格抬升分别为 135.54、135.67 mm。

程序自己返回 `motions complete; object placement unverified`。独立评测器另行确认位置、支撑、稳定性、手部撤离、右臂静止和柜体接触条件。**实物上不会自动得到这份仿真评分。** 放置验证仍是迁移缺口。详见[现场前置核对](readiness.md)。

**这段录像也包含一次提前接触。** 工况 893231674 在 6.60 秒观察到拇指与红罐接触几何重叠约 6.00 mm。直到 7.62 秒才观察到闭手，之前红罐水平偏移一度达到 9.16 mm。这些是[仿真中的过程测量](limits.md)，不能等同于实机受力或实际精度。

## 核对原始证据

开发机实验根为 `outputs/pyrobot-p7/research/campaign-sgFvoJue/`。

- `8/K3r1/author/` 保存目标、模型参数、全量工具调用与回答。`development.json`、`code/`、`feedback/` 和 `findings.md` 对应上表。
- `8/K3r1/selection.json` 和 `assessment.json` 保存选版、分区与自动归档判定。`checkpoints/8/K3r1/audit.json` 为附加网格复核。
- `standalone/K3r1.json` 含无模型回放的来源哈希、误差及录像相对路径。`standalone/run.py` 是本次核验脚本。正常使用只需上面的标准命令。

## 不依赖分割服务的搬运实例

第 9 批 C 组的首次独立生成 C2r1 用时 598 秒。目标是用左手把红罐移到柜面中心沿基座 Y 正方向偏 190 mm 的位置，黑罐全程偏移不超过 10 mm，其余抬升、姿态、释放和稳定条件不变。模型得到了增强反馈，没有使用历史策略或参考程序。

| 版本 | 作者的假设和选择 | 合格抬升 | 柜体碰撞 | 完整搬运通过 |
|---|---|---:|---:|---:|
| v00 | 用头部图像估计柜面中心，假设柜面为正方形 | 13/15 | 1/15 | 0/15 |
| v01 | 增加腕部观测，实测靠近手臂一侧的边界 | 4/15 | 0/15 | 4/15 |
| v02 | 在保持工具主轴的前提下允许各个航点选择不同方位 | 15/15 | 0/15 | 15/15 |

三个版本都正常结束，抬起来也可能放不对。v02 在后续检查、历史回归和盲测中通过 15/15、50/50 和 50/50，初版在相同盲测为 0/50。[当前版本再回放 50 场](c2r1-replay.csv)，采样轨迹和通过判定全部一致。红黑两物体中较大的终点误差范围为 5.47～7.42 mm。标准场景通过不代表能在不同物体顺序下成功。策略在完成指令后仍明确报告未独立核实放置和稳定性。

下面的回放使用作者提交的原始字节，不需要 SAM3 或模型服务。

```bash
(
  export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  export ASPIRE_PYROBOT_VISION=0 ASPIRE_PYROBOT_FEEDBACK=1
  export ASPIRE_PYROBOT_PLANNING=1 ASPIRE_PYROBOT_TRAJECTORY=1
  .venv-pyrobot/bin/cap-harness run --benchmark pyrobot-sim --suite g1_swap \
    --task-id 2 --seed 218504996 \
    --program reports/pyrobot/g1-swap/p7/p7.5/policies/C2r1.policy \
    --output-root outputs/runs/replay-transfer
)
```
