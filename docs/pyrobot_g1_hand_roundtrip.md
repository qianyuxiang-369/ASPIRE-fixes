# G1 MuJoCo · S6 双手张开时，原始反馈作为目标会被拒绝

**影响范围**　已在 `pyrobotool_backend` 提交 `8143eab5425ce36a2b389aabaa2b50624641e820`、Python 3.11、MuJoCo 4.2.0 的默认 G1 快照复现。Flat60 修订对应的后端 `463e112bf2c0523a42a8a55433f34a58e27100ce` 在默认场景复测结果相同。左右手均受影响。未验证其他机型及硬件。

调用方读取灵巧手当前角度，做完手势后原样恢复时，可能收到 `INVALID_ARGUMENT`。下方示例只初始化本地仿真模型并校验请求，不启动网络服务或下发动作。无需 ASPIRE、SDK、图形窗口或机器人。

## 最小复现

在 Backend 仓库根目录执行，使用已装好官方 G1 MuJoCo 依赖的 Python 环境。ASPIRE 工作区可先在项目根目录激活 `.venv-pyrobot-mujoco`，再进入 `third_party/机器人统一接口/repos/pyrobotool_backend`。

```bash
PYTHONPATH="$PWD:$PWD/src:$PWD/third_party" MUJOCO_GL=egl python -B - <<'PY'
import json
import math
from scripts.g1_mujoco import FOLDER, MujocoG1
from pyrobot_backend.control import ControlRequestError, validate_control_request

profile = json.loads((FOLDER / "profile.json").read_text())
robot = MujocoG1(json.loads((FOLDER / "mujoco-ready.json").read_text()))
for side in ("left", "right"):
    q = robot.hand_positions(side)
    upper = robot.axes[side][0]["upper"]
    print(side, q, "limit", upper, "error", q[0] - upper, "ULP", math.ulp(upper))
    for value in (q[0], upper, upper + 0.001):
        request = dict(kind="skillhand", targets={side: [value, *q[1:]]}, duration_s=0.8)
        try:
            validate_control_request(request, profile)
            print(value, "accepted")
        except ControlRequestError as exc:
            print(value, exc)
PY
```

## 实测结果

默认张开状态的六轴原始反馈为 `[3.7891000000000004, 0.1152, 0.1152, 0.1152, 0.1152, 3.1416]`，单位为弧度。仅替换第一个值，其余输入保持不变。

| 拇指屈伸目标 | 左、右手实际校验结果 | 预期 |
|---|---|---|
| `3.7891000000000004`，来自自身反馈 | 拒绝，提示 `targets.left[0] must be <= 3.7891` 或右手对应错误 | 合法边界姿态的反馈应能原样写回 |
| `3.7891`，配置上限 | 接受 | 接受 |
| `3.7901`，超出 0.001 rad | 拒绝 | 拒绝 |

## 原因与建议

`scripts/g1_mujoco.py` 的 `MujocoG1.hand_positions()` 从关节位置还原角度。拇指张开时 fraction 为 1，`lower + fraction * (upper - lower)` 算出的值比 upper 高 `4.440892098500626e-16` rad，正好是该处相邻两个浮点数的间距。随后 `src/pyrobot_backend/control.py` 对上限作严格比较，拒绝这份反馈。`hand_goal()` 还会再次校验上下限。

建议在仿真端还原角度时对精确端点直接返回配置中的 lower 或 upper，保留控制入口对越界输入的校验。回归覆盖左右两侧、全部轴、张开和闭合两个端点，验证“读取 → 原样校验 → 写回 → 再读取”一致，另测明显越界仍须拒绝。ASPIRE 未修改或截断反馈。
