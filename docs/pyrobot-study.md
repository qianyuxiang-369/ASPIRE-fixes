# G1 双罐场景的离线对照实验

研究问题是固定生成预算时，上一轮程序和真实失败反馈能否让下一轮独立策略更有效。提放、平移、换位共用同一机器人与工位，不能据此推断跨场景性能。一次在线会话允许多次调用，也不等于一次完整程序的预算。

常规任务使用 [原生 Fix Loop](pyrobot-g1-swap.md#原生-fix-loop)。这里的 CSV 入口仅用于预先指定实验矩阵或复现历史对照。每一行调用统一的 `scripts/pyrobot_g1_swap.py --strict-score --video`，保留无种子工位的严格评分和录像。

## 运行环境

用 PyRobot 专用环境，参照 [PyRobot 说明](pyrobot.md) 准备 SDK、官方 Backend、MuJoCo、G1-swap 和本地 simple 求解器。保持 SDK、Backend、rosbridge 的提交一致，保存版本、环境、求解器参数和启动器的校验值。批次间更换求解器时使用独立目录。实验入口不接收设备 URL，每一行新建本地 G1-swap、回环 HTTP 服务和 ASPIRE MCP 会话。只读定位任务不开运动权限。任务执行使用冻结的 ASPIRE 启动器，策略回放不调用模型。

以下命令从 ASPIRE 根目录执行。可以把 PYROBOT_REPOS 指向三个官方仓库的干净归档父目录。在本机 19125 启动与该组设置一致的求解器后，传入自己的实验目录。Codex 需要已登录，建议用独立工作目录，关闭 shell、记忆和其他 MCP 工具。实验输入来自本地受信任的清单，输出目录须由本批独占。

```bash
export PYROBOT_REPOS="${PYROBOT_REPOS:-$PWD/.venv-pyrobot/repos}"
backend="$PYROBOT_REPOS/pyrobotool_backend"
export PYTHONPATH="$PWD/scripts:$backend:$backend/src:$backend/third_party"
export MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
.venv-pyrobot-mujoco/bin/python experiments/pyrobot/study.py \
    "$RUN/schedule.csv" --solver-port 19125 --workers 4
```

## 清单与续跑

生成组的最小 CSV 如下。文件名用安全的本地标识符。与清单同目录的 UTF-8 文本文件 `base`、任务名文件和 `single` 或 `online` 依次拼成任务，均应保留换行。任务名为 locate、lift、transfer、swap。previous 是同一表中本系列上一轮的 run_id，程序和反馈来自上一轮真实日志。预检重提时只选最后执行的程序，若全部被拒则选最后一次提交。无程序时仅反馈未提交。

```csv
run_id,task,mode,previous,model
B1,transfer,independent,,gpt-6.1-terra
C1,transfer,feedback,,gpt-6.1-terra
C2,transfer,feedback,C1,gpt-6.1-terra
D1,transfer,online,,gpt-6.1-terra
```

离线组的 CSV 不需要模型或提示文件。用同一原文做成对回放。

```csv
run_id,task,variant,policy
base,transfer,full,frozen.py
shifted,transfer,object,frozen.py
```

重启前确认没有其他调度器占用同一批目录，原命令重跑即可。调度器检查执行回执、仿真标识、程序摘要、输入、分数和非空录像，保留任务失败，未完成目录重命名后再运行。修改输入请用新批次。检查点以场次为单位，不能从某条运动中间继续。跨表不能同时复用输出标识符。不要只看退出码，检查模型连接、是否提交程序及实际执行次数。全量验收另需解码 MP4 核对帧数。

## 独立计分

- full 为原始场景。head_rgb 保留头部 RGB 与双腕 RGB-D，wrist 移除头部相机，mono 移除所有深度，noise 叠加固定随机种子、标准差 5 mm 的独立深度噪声。均为仿真消融，未模拟真实相机全套误差。
- arm、object、mixed 分别改变手臂起点、红罐平面位置及两者，数值见 [场景条件](../scripts/pyrobot_swap/scenes.py)。transfer 的放置中心固定，lift 以本场真实起点为准，swap 交换本场两罐起点。场景真值只用于初始化、录像和评分。
- locate 要求采图成功，末次程序返回 red、black 两个 base_link 米制三元列表，各误差不超过 10 mm。缺证据的 None 不计成功。
- 物理任务复用 G1-swap 的夹持抬升、柜面支撑、放开、直立和 1 秒稳定评测，额外检查每个积分步的柜体接触、右臂变化和非换位任务的黑罐偏移。这里没有覆盖所有自碰撞。max_slip_m 是掌内参考点与罐心的最大距离，包含初始偏心。独立程序只允许一次带 SDK 调用的提交，在线组可分段。状态按 50 Hz 采样，录像为 15 fps，推理等待不计入物理时间。
- execution.json 记录模型或回放来源、耗时和程序摘要，score.json 保存独立评分，run 目录保存事件、策略、数组和图像。检查实际 API、失败分支和现场依赖时参见[运动学预检](pyrobot-preflight.md)与[部署检查](pyrobot-deployment.md)。

这里的五轮对照复用 ASPIRE 的跨轮反馈机制，没有启用 EvoSearch、读取历史解或借用评测器控制运动。用不同工况重放同一策略是配对观测，不增加独立生成的样本数。

## 原生 Fix Loop 的可选开发反馈

使用原生 `pyrobot-sim` 跑完一份策略后，将一个或多个开发集的单场运行目录传给以下命令。示例中的目录应包含 `outcome.json` 和 `evaluation/protocol.json`。

```bash
.venv-pyrobot/bin/python experiments/pyrobot/feedback.py "$run_dir"
```

输出包含任务与程序结果、柜体接触、位姿指令、夹持抬升、终态释放和首个错误。单臂逆解被本地求解器拒绝时，报告给出请求目标、求解残差和容差。仅记录实际提交的请求，无法判断尚未调用的后续路径。位姿调用返回成功不代表已经接近目标。

[仿真 Fix Loop 入口](pyrobot-g1-swap.md#只输入任务)使用 `report(runs)` 汇总已结束的开发场次。基础组看到任务和程序结果、错误及自己返回的值。开启过程反馈后，作者还可以看到调用与接触、碰撞、终态误差、逆解失败之间的关联。求解器内部关节初值、物体真值坐标和场景生成参数不提供给作者。策略运行时不可读评测结果。

`rank(rows)` 沿用原生的前两项，依次比较任务通过数与程序正常结束数。托管入口对同分版本再按完整协议通过数、无接触标记场数、未标记场次中抬升且最终释放、抬升、成功移动和进入 SDK 的场数依次比较。接触标记包括柜体碰撞和后续新增的机器人自接触筛查，不包括正常的手物接触。每场每项最多计一次。仍同分时选 AST 节点较少的版本，再用源码 SHA256 稳定破同分。对照实验先冻结规则和工况分区。

零场通过完整协议的选定版标为 `failure_sample`。若另一失败版本达成更多中间目标，`progress_only` 保留其编号供诊断，可能伴随碰撞，不能用于部署。至少一场通过的选定版标为 `development_pass`，仍需审计输入来源、独立回放、核对现场能力和单独的真机验收。

## 读配对结果

用 `assessment.json` 对照 `first_blind` 和 `selected.blind`。先按独立作者记录首版、选定版、新增成功和退步，再在相同模型、预算和能力条件下汇总。三次冷启动在五十个相同工况上产生三份策略与一百五十个结果。统计生成稳定性时样本量为三，估计单份策略的工况覆盖时样本量为五十。相同程序按相同工况复用结果，不能重复计费或增加样本量。

代码预检失败保留在 `author/*.jsonl`，不消耗一整个开发集。已执行但未动、部分执行、执行异常和碰撞都保留在分母中。程序完成、机械臂移动、物体抬升和整项成功分别统计。直接比较同一作者首版与选定版，只能说明当前生成与修订流程的净变化；要拆分执行反馈与额外生成预算的作用，须另设等预算的独立生成或无反馈修订组。
