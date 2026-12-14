# v159c　复算、复跑与字段

[协议](protocol.md) · [机制](method_zh.md) · [配置](lock.json) · [报告](report_zh.md) · [运行环境](results/environment.json)

## 读取已公开结果

从本目录执行。第一条使用 Python 标准库和仓库此前的计分代码。跨批复核另读 [v159](../transfer_boundary_v159/results/finite.csv) 和 [v159b](../transfer_signed_v159b/results/finite.csv) 的有限动作表。绘图依赖 Matplotlib 和 NumPy。数值测试需要 PyTorch 与支持 HiGHS 的 SciPy。

```bash
python3 -B analyze.py
python3 -B plot.py
python3 -B check.py
```

[数值检查](check.py)先运行此前的 36 组离散解对照和 13,122 个前后分数组合，再对照独立数值积分、导数、并列胜负、排除本例和教师梯度。追加 48 个小问题枚举所有可行动作，核查共同下降的可行值与上界。线性子问题允许有界近似，不把有限步的真实收益当作求解精度。

## 复跑

在保留同级依赖的环境中按 [v159 的资源准备说明](../transfer_boundary_v159/reproduce_zh.md)使用单独的空 results、cache 目录和三个只读资源链接。保留原图像数据、语言数据及本地取得的模型。三轮连续运行时共用首次校验的 start_epoch 和三小时限制。原服务器物理 GPU 5 使用 `MODE=check LANE=0 bash start.sh` 做数值检查。通过后分别给 LANE 赋 0 至 3，按 `MODE=train LANE=0 bash start.sh` 的形式启动四路。完成后核对全部退出状态和 18 个流级 JSON，统一分析。已训练的轨迹与新协议不能混用。

[共用训练脚本](../transfer_boundary_v159/train.py)读取可选的实际响应、联合求解及教师筛选项。未启用时沿用 v159 和 v159b 的定义。所有目标均以真正的浮点写回结果评分。可能的运行差异包括求解器时间限制、矩阵乘法和词表输出的浮点舍入。

## 读表

- [每条流](results/paired.csv)及[完整汇总](results/summary.csv)含全部 25 个动作。delta 是相对普通终点 W 的完整准确率差。主分支 joint 的[判据](results/decision.json)先按批独立计算宽松 gate，再判断相对 H 的真实取舍。旧字段 bound 和 net 仍指前两轮的损伤与净错误上界，联合扰动风险看本轮的 coupled 字段。
- [分差明细](results/finite.csv)、[目标汇总](results/bounds.csv)、[主分支差值](results/contrasts.csv)、[删类序复核](results/leave_order_out.csv)、[迁移](results/transfer.csv)沿用前轮的列。有限分支的比较包含普通终点、两半平均、H 与本轮 12 个分支。lost 和 won 以 W 的预测为参照。
- [直接转换](results/transitions.csv)与[直接变化汇总](results/outcomes.csv)的 old、new、avg、risk、check 以及 new_lost、new_won、new_within、new_cross 均为相对 H 的差。risk、check、new 是 A、B、D。h_lost、h_won 是相对 H 的直接翻错与纠正比率，以整份面板为分母。coupled 和 independent 是乘 100 的扰动错误概率，active_misses 是答错且扰动后胜出概率介于零和一之间的样本比例。gain 是 H 的损失减去动作的损失。交叉熵使用原单位。moved 在逐流表中表示相对 H 改动了角度，在汇总表中为改动比例，moved_up 对应改动条数，仅对新生成的动作定义。
- [控制实验](results/differences.csv)是 arm 减 reference。字段带 up 或 down 时只统计数值升降。比较不同的上界、扰动概率和交叉熵时不能把它们的绝对值等同。guard_coupled、protected、guard_ce 分别对 coupled、net、cross_entropy 的相同两候选再作教师筛选。
- [共同求解记录](results/common.csv)与[联合候选通过数](results/candidate_counts.csv)按半径分别记录。common_gain 取两项归一化的一阶收益中较低者。actual_new 是该分支新风险的下降量，actual_teacher 是教师交叉熵下降量。both 指两者实测都不变差，counts 指真实翻错数和完整正确数都不变差。accepted 是两者的交集。active 仅计实际发生变化的可行候选。[全体候选](results/trials.csv)及[求解汇总](results/solver.csv)另含单目标分支。[资源记录](results/resources.csv)包含全部对照与评分时间。
- [跨轮复核](results/across.csv)按各分支真实覆盖的流数配对汇总。原始联合损伤在三轮均存在，净上界两轮，联合求解一轮。删一类序时同步移除三个模型相应的流。这个描述性检查不混用分支，不重判主分支。公开结果不含样本、逐例输出、原始分差方向、模型参数或第三方资源。
