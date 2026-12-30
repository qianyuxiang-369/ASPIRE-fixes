# PyRobot 单臂路径离线预检

[preflight.py](../experiments/pyrobot/preflight.py) 直接读取本地机器人 profile、URDF 和末端目标。它使用 rosbridge 仓库中的 `kinematic_solver`，无需启动后台服务、创建 SDK 会话或执行策略。它不会向真机发送指令。

## 输入

准备 JSON 文件，包含三个字段。

- `arm` 取 `left` 或 `right`。
- `joints` 是初始关节名到读数的映射。旋转关节用弧度，移动关节用米。必须提供基座到手部的整条运动链。G1 除七个臂关节外，还需提供升降和躯干俯仰读数。只拿到手臂状态时，不能擅自将缺失读数填零。
- `targets` 是有序的绝对末端目标列表，每项沿用 SDK `Pose6D` 的 `x,y,z,qx,qy,qz,qw`，使用米和 XYZW 四元数。坐标系默认为 `base_link`，TCP 来自 profile 的 `ee_links`。相对动作须先依据对应的起点转换，工具不推测相对动作、手部操作或条件分支。

以下只示范输入格式，使用空路径。真实实验应由记录或规划器提供完整的初态和目标。

```json
{
  "arm": "left",
  "joints": {
    "joint_lift_body": 0, "joint_body_pitch": 0,
    "left_arm_joint1": 0, "left_arm_joint2": 0, "left_arm_joint3": 0,
    "left_arm_joint4": 0, "left_arm_joint5": 0, "left_arm_joint6": 0,
    "left_arm_joint7": 0
  },
  "targets": []
}
```

## 运行

按 [G1-swap 环境说明](pyrobot-g1-swap.md) 准备独立仿真环境。从仓库根目录执行，使用与双罐仿真一致的 simple 求解参数。

```bash
repos="${PYROBOT_REPOS:-$PWD/.venv-pyrobot/repos}"
PYTHONPATH="$repos/rosbridge" OPENBLAS_NUM_THREADS=1 \
  .venv-pyrobot-mujoco/bin/python -B experiments/pyrobot/preflight.py \
  "$repos/pyrobotool_backend/configs/robots/agibot_g1/profile.json" plan.json \
  --iterations 100 --damping 0.0002 > preflight.json
```

省略两个求解参数时使用当前官方 simple 默认值。对照实验需要核对输出中的模型指纹、坐标系、TCP、容差和实际参数。部署时必须另行核对所用求解器及参数。

## 解读

- 逐点求解逆运动学，再用官方正解校验候选关节，合格候选作为下一点初值。输出 `steps` 按序保留关节、位置误差（米）和姿态误差（度）。`status=passed` 表示全部已提供目标通过，退出码为 0。
- 首个被拒目标只保留误差，`first_rejection` 为从 0 起数的目标下标，后续目标未检查。`unreachable` 表示当前种子、参数和容差下未通过，不能推出没有其他解。`empty` 表示未给出目标。两者退出码均为 1。输入缺失或格式错误会报错。
- 轨迹分析可在 Python 中调用 `trajectory_metrics(service.model, arm, times, positions)`。时间戳以秒计，关节列顺序与 `service.model.arm_joints[arm]` 一致。输出采样中最小关节限位余量、对应关节与时刻、相邻采样的平均速率相对 URDF 速度上限的最大比值。仅适用于有上下限和速度上限的关节。G1 臂关节余量单位为弧度。
- 单臂逐点通过不证明路点之间连续可行。它不检查碰撞、关节插值、持物状态、动力学或抓取稳定性。历史动作可能因策略分支或早停而截断。改变求解参数后，还需重新仿真才能评估新轨迹的任务表现。历史录像、接触和采样数据只能评价原轨迹。

## 开发期的拒绝诊断

`pyrobot-fix` 在增强反馈组提供只读开发工具 `check_path`。输入由作者提出的 1～64 个绝对 TCP 目标，预算为每个任务八次。工具只对观测到的初始臂状态和标称固定躯干有效。先以官方 FK 核对实测 TCP，超差就拒绝推断。策略无法访问这个工具。执行后的诊断也不改变请求、重试动作或把关节解发送给作者。

| 返回值 | 证据范围 |
|---|---|
| `tcp_position_beyond_reach` | 即使放开方向，肩到目标距离仍超过链长上界 |
| `wrist_beyond_reach` | 给定 TCP 方向后反推的腕心太远，已计入容差 |
| `wrist_inside_elbow_limit` | 关节允许的弯曲程度不足以折叠到要求的距离 |
| `other_numerical_seed_passed_fk` | 换初值后存在一个通过求解器关节和 FK 检查的解。尚未验证控制器 J4 条件、执行和碰撞 |
| `unresolved` | 边界不能排除，有限次数搜索也没有找到证据。原因仍未确定 |

详见[历史逆解审计](../reports/pyrobot/g1-swap/p7/p7.2.3/README.md)。传入完整关节状态的命令行工具仍输出详细关节解，开发工具只返回残差、最大关节变化和诊断。

## 策略内的候选检查

[可选规划入口](pyrobot-g1-swap.md#可选的-g1-离线规划与轨迹回放)通过独立进程读取与官方求解器相同的 G1 URDF。局部数值 IK 以较严格的参考精度寻找关节候选，最终由 SDK 与 Backend 决定是否接受。无解只表示本次采样和数值搜索未找到解。不能把 `plan_paths` 的失败改写为官方 `IK_UNREACHABLE`。

- 只建模标称固定躯干。工具根据实测臂关节计算 TCP，位置偏差大于 0.5 mm 或姿态偏差大于 0.001 rad 即拒绝。它不能从单臂状态还原头部和被动臂，也不支持把 J4 停放零位直接作为活动支路起点。
- 在关节插值上每步最大约 0.012 rad，检查活动臂、张开的简化手、标称躯干、头部、底座和显式传入的轴对齐障碍盒。底座使用公开网格各连通部件的包围盒，边缘可能误拦。未传盒子时没有环境避障。未包含负载、对侧手臂、视野外物体和实际伺服跟踪误差。`joint_margin_rad` 默认为零，成功轨迹仍可能贴近关节边界。
- 仿真另以物理步记录柜体接触，以约 50 Hz 保存的关节状态筛查自接触。筛查用于选版和冻结，不改变原始任务评分。相邻采样间的短暂碰撞、真实手型变化都可能漏检。进入真机验收前须有独立的完整轨迹检查。

## 自检

```bash
.venv-pyrobot-mujoco/bin/python -B -m pytest -q tests/test_pyrobot_preflight.py
```

工具沿用 rosbridge 内部的目标、关节和正解校验函数。更新依赖时应在已安装本地求解器的环境重跑测试，并检查测试有无跳过。
