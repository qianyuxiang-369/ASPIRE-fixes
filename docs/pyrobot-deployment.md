# PyRobot 冻结策略的迁移核对

`experiments/pyrobot/deployment.py` 只提供归档、能力对比和只读采样。三个子命令都不运行策略，不启动 Agent，也不下发运动、扫描或停止。只有 `inspect` 会连接指定的 Backend 并占用独占会话。

## 在开发机离线归档

在 ASPIRE 根目录执行。将 `RUN` 指向一次已验收的独立策略回放目录。输出目录需要是新目录。下面以依赖左手开度、允许头部与左腕相机二选一的策略为例。

```bash
PY=.venv-pyrobot/bin/python
TOOL=experiments/pyrobot/deployment.py
RUN=/path/to/replay
BUNDLE=outputs/pyrobot-agent/frozen-candidate
"$PY" -B "$TOOL" freeze --policy "$RUN/policy.py" --session "$RUN"/run/*/session.json \
  --out "$BUNDLE" --rgbd head,left_wrist --state left:opening_ratio \
  --evidence "$RUN/execution.json" --evidence "$RUN/score.json"
```

- `freeze` 调用适配层的语法和签名预检，提取所有分支里的 SDK 方法，并用 `required_parameters` 记录 `joint_reference` 和 `hand_events`。SDK 不发送显式的 `None`。空事件列表 `[]` 仍会发送该字段，但不需要手部权限。变量形式的事件列表按可能包含手部动作处理。运动策略另需后端声明 `stop`。含跨会话数组引用或 MuJoCo 专用方法的程序不能打包。若原会话有 `policies/`，候选文件必须与其中一份逐字节一致。
- 按策略实际依赖填写可空字段和相机条件。单独的 `--rgbd head` 要求头部 RGB-D。重复两次 `--rgbd` 表示两组条件都要满足。单组中逗号分隔的相机可互相替代。工具不推断程序分支能否执行，主相机有失败分支时需要人工核对。
- 包内包含原始策略、会话快照、指定附件与 `manifest.json`。使用 `--evidence` 附上该版本的评测、工位测量或标定记录。复核策略摘要与原始执行记录一致，另存清单以便交接。比对时会按清单核验文件哈希。清单不提供签名认证。
- 单个在线步骤可能依赖 Agent 之前的动作或推理。打包前要从干净初态回放完整程序，通过独立评测确认任务结果。

## 用官方参考配置做离线对比

以下命令在 Backend 隔离环境中读取本地参考配置，只运行静态能力判断。保留仓库版本，避免混用不同版本的结果。

```bash
ROOT="${PYROBOT_REPOS:-$PWD/.venv-pyrobot/repos}/pyrobotool_backend"
REV=$(cat "$ROOT/REVISION" 2>/dev/null || git -C "$ROOT" rev-parse HEAD)
REF=outputs/pyrobot-agent/reference.json
PYTHONPATH="$ROOT/src:$ROOT/third_party" .venv-pyrobot-backend/bin/python -B - \
  "$ROOT" "$REV" > "$REF" <<'PY'
import json, sys
from pathlib import Path
from pyrobot_backend.capability_policy import evaluate
from pyrobot_backend.robot_api import FIELDS
base = Path(sys.argv[1]) / "configs/robots/agibot_g1"
profile = json.loads((base / "profile.json").read_text())
profile["sdk"] = json.loads((base / "sdk-deployment.json").read_text())
caps, details = evaluate(profile)
print(json.dumps(dict(source="reference " + sys.argv[2], capabilities=caps,
                      supported_parameters={k: sorted(v) for k, v in FIELDS.items()},
                      blockers=details["blockers"]), indent=2))
PY
"$PY" -B "$TOOL" compare --bundle "$BUNDLE" --target "$REF"
```

`compare` 返回 JSON。退出码 1 且有 `blocked` 表示已核对的配置或样本有缺口，2 且有 `unverified` 表示证据不足，0 仅说明所列接口与观测条件通过。解析或文件校验失败会直接报错。请同时查看 `errors` 和各项差异，尤其是非必需相机失效的情况。

新旧 SDK 都标为 `0.1.0`。目标 JSON 的顶层 `supported_parameters` 按方法列出 Backend 接受的完整字段。缺少方法的字段清单时，所需参数记入 `unverified`。清单明确缺少某字段时，记入 `blocked`。比如旧 Backend `463e112` 支持 `move_to_pose`，却会拒绝 `joint_reference`。

旧策略包缺少参数记录时，工具从已校验哈希的策略重新提取参数和隐含权限，保留清单中的原有要求。带手部动作的轨迹即使没有直接调用 `set_gripper`，仍需目标环境开放该权限。

Backend `9359b6d` 的 G1 参考配置列出了 `move_joint_trajectory` 和 `set_gripper`，头部相机声明 RGB，双腕声明 RGB-D。使用头部深度的策略仍缺少必要输入。实际许可和相机数据以本次会话为准。

## 现场只读核对

仅在另行批准只读检查、现场负责人确认目标服务与独占会话可用后进行。工具不探测地址，不重连。下列命令需要预先设置 `BACKEND_URL`，并选用新的输出文件名。

SDK 只读快照没有参数清单。若需核对扩展参数，请从现场已确认的同一 Backend 版本提取上述 `FIELDS`，在快照副本中补充 `supported_parameters`，保留原始快照与版本证据。不要用客户端签名推断现场支持情况。字段检查不验证求解器能力或轨迹可行性。

```bash
SAMPLE=outputs/pyrobot-agent/field-01.json
"$PY" -B "$TOOL" inspect --backend-url "${BACKEND_URL:?}" --out "$SAMPLE"
"$PY" -B "$TOOL" compare --bundle "$BUNDLE" --target "$SAMPLE"
```

1. SDK 建立会话，读取能力，按声明逐臂读取状态与原始力，逐相机采一帧，退出时关闭会话。先确认采样命令正常结束并检查错误。状态包含关节、末端位姿、开度与时间戳。力数据的时间戳可能为空。
2. 采样只保存相机名称、时间戳、图像尺寸、有效深度像素数、内参和位姿等摘要。RGB-D 检查要求尺寸匹配、焦距为正、位姿存在且至少一个深度值为正且有限。另行核对目标区域可见性、深度覆盖、标定精度及连续观测新鲜度。
3. 核对机型、末端链接、关节顺序、手部命令验证状态和实测 `opening_ratio`。独立手指姿态下开度可能为空。核对工位坐标、初始姿态、底座和躯干状态，向现场团队获取 SDK 未提供的关节状态和当前控制配置。
4. 只读证据不能验证执行路径、碰撞、抓持或停机效果。将缺口交给相应维护人核实，保留原始快照。工具没有真机执行入口，后续运动验收需要独立安排。
