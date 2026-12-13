# 复算 v151

[预案](protocol.md) · [参数](lock.json) · [机制与保证范围](method_zh.md) · [报告](report_zh.md)

在本目录执行以下命令。第一项仅用标准库和九份 pair 聚合记录，第二项使用 Matplotlib。第三项使用 PyTorch、NumPy 与 SciPy，自动在可用的 CUDA 设备或 CPU 上检验小问题和旋转恒等式。无需下载训练样本就能复算主表。

```bash
python3 -B analyze.py
python3 -B plot.py
python3 -B check.py
```

- [逐流成绩](results/paired.csv)与[分组统计](results/summary.csv)的 old、new 为两任务各自完整输出的开发分数，risk、check 为约束与独立面板。within 限制为本组类别，restricted 限制为两组已见答案。cross 是组内本来能答对但被另一组挤掉的百分比，rest 是限制到两组可答对但全词表答错的百分比。other 则统计全部预测成对方组的样本。两者分母均为各自完整面板。
- lost 为原模型答对而干预后错误占全部输入的百分比，conditional_loss 则除以原本正确的数量。won 为从错误变正确，bad 为未保住一半原余量的样本占比。rms 为逐例余量缺口的均方根，ce 为自然对数交叉熵，delta 前缀表示相对普通终点。[事件计数](results/events.csv)可复核分母、并列和真实翻转。[直接对比](results/contrast.csv)统计 joint 减各分支的配对差，negative 表示数值降低，对错分率有利。
- [全部候选](results/actions.csv)记载目标与实际改动距离、各训练梯度内积、写回相对误差和终止原因。error 按原旋转距离归一化，norm_error 为累计位移范数的相对变化。[逐次投影](results/path.csv)中 solver_error 为归一化约束的最大正违反量。第零步表示投影后的起点，guard2 和 guard3 分别限制两个和三个梯度。stop 为 met 时选向样本上的目标已达到，limit 为轮次用尽，nonseparating 表示新近似无法把当前点与零点分开，invalid 表示本次候选无效。CSV 的 reason 列对应原记录中的 stop。
- [运行统计](results/timing.csv)按每条流给出训练加评价、各候选额外计算和单进程峰值分配。[预设判定](results/decision.json)的 expand 仅在所有条件同时满足时为真。

## 实际训练环境

依赖[原始任务与只读数据约定](../transfer_balance_v148/reproduce_zh.md)、[共享训练器](../transfer_state_v141/train.py)和 [v150 原旋转与线性对照](../transfer_pressure_v150/train.py)。在同级独立目录放置本版本脚本、配置和指向 v135 的 external.py、data、resources 链接，准备空的 results 与 cache 目录。脚本沿用原机的环境、数据盘和 GPU 5。先运行 MODE=check、LANE=0 的 bash start.sh，校验通过后以 MODE=train 和 LANE 各取 0 至 3 执行同一脚本。所有进程共用 start_epoch。迁移到其他机器时应调整启动脚本的环境、挂载和 GPU 设置。

## 求解检查修复

首轮将投影最大约束误差与权重写回误差记到了同一个 error 字段。后者覆盖前者，导致候选有效性只检查了写回误差与梯度符号。检查代码修复为同时核验两种误差。原有种子、拟合步骤、动作、对照和门槛均保留，共用首轮时钟复跑。仓库内 pair 文件只取修复后的记录。原始记录仅用于审计，不能当作独立重复。[复跑比较](results/repeat.csv)由 [recheck.py](recheck.py) 对原机的两套分离结果目录生成，复算主表无需调用它。该程序只比较定义的选择、动作统计和分数，不验证逐参数相等。
