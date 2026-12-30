# G1-swap 左臂 IK 离线复核单

**请求确认 simple 求解器的缩步行为和错误反馈。** 仅涉及仿真与离线计算。七个回归样本在 [upstream-cases.json](upstream-cases.json)。这份数据含求解目标和关节初值，不能直接作为运动轨迹使用。

## 版本与复现口径

- rosbridge `301c88093b196697aef2152d8f1c8cd3ac494385`，pyrobotool_backend `9359b6d2b297cd710770df74d530644b431cc712`，G1 的 profile.json 和 model.urdf。JSON 内含 URDF 指纹、关节顺序及误差阈值。
- 只加载本地 kinematic_solver 的 simple 模型。使用 base_link、Link_hand_l、米、XYZW 四元数、弧度，仿真参数为 100 次上限、damping 0.0002、rot_weight 0.4。验收使用统一 FK 校验，位置 ≤5 mm、旋转 ≤2°。
- 逐条以 request 内的 side、target、joints 做本地逆解并复核正解，和 expected 对照。若有 alternate_init_only，用它的 joints 只替换数值初值，保持同一目标。这里没有创建服务、会话或发送请求。
- first_iteration_data 中 actual 为官方首轮各试探误差与初始误差之比，fixed_origin 为同一轮基点重新计算的诊断对照。误差为求解器内部加权范数。same_origin_step_test 记录整次独立数值复算的结果，不代表上游已修复。

## 需要复核的三个问题

1. **缩步起点。** kinematic_solver/simple_backend.py 第 96～111 行在试探失败后保留了改写过的 values。无裁剪时，名义上的 1、0.5、0.25、0.125 步对应相对原点的累计 1、1.5、1.75、1.875 步。有关节裁剪时累计值会变化。请确认是否本意为相对同一轮起点缩步，并核对实际迭代计数。当前 solve 返回的 iterations 是上限。
2. **初值与诊断。** A3r1-v00:51:1 原初值第一轮退出，FK 误差约 666 mm、90.46°。保持原始目标换用示例中的数值初值，官方求解器得到约 0.0294 mm、0.0096°。该示例只验证数值行为，不评价抓取方案。建议区分未收敛、限位、容差超限等证据，避免将一次求解未通过解读为数学上无解。
3. **失败详情传递。** kinematic_solver/service.py 的 RequestError 包含位置、方向残差。Backend 的 kinematic_solver.py 接收 details，robot_actions.py 第 173～175 行转换 Fault 时只传递错误码和消息。请评估保留非敏感残差、容差和停止原因。保持原有权限、关节限制和验收标准。请另外确认现场使用的机型、TCP、URDF、求解器及实际部署参数，仿真结果不能代表现场版本。

## 影响范围

复算 1,023 个历史请求时，原算法对照与官方返回关节逐项一致。独立数值对照只改变缩步起点，保留原始验收阈值和其他条件，原有 691 次合格解全部保留，P7 额外 4 次、历史交换额外 1 次通过。仍需官方独立回归。P7 另有 285 个目标违反当前模型的必要几何条件，不能靠增加迭代次数解决。
