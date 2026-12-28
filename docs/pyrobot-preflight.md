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
repos="${PYROBOT_REPOS:-$PWD/third_party/机器人统一接口/repos}"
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

## 自检

```bash
.venv-pyrobot-mujoco/bin/python -B -m pytest -q tests/test_pyrobot_preflight.py
```

工具沿用 rosbridge 内部的目标、关节和正解校验函数。更新依赖时应在已安装本地求解器的环境重跑测试，并检查测试有无跳过。
