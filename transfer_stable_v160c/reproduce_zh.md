# v160c　重算与复跑说明

[实验协议](protocol.md) · [方法](method_zh.md) · [结果](report_zh.md) · [冻结设置](lock.json) · [资源起点](results/start.json)

先保留同级 v160 与 v160b 目录。在本目录用 Python 3.10 或更新版本运行以下命令。数值检查需要 PyTorch、NumPy 与 SciPy，分析只用标准库，绘图需要 NumPy 和 Matplotlib。

```bash
python3 -B check.py
python3 -B analyze.py
python3 -B plot.py
```

- [数值检查](check.py)核对样本设置、方向一致性极端情况、每一侧的预算守恒、解的可行性和三步复合后奇异值不变。旧参考的实际重算见[配对核对表](results/replication.csv)。same 核对全部聚合计数和竞争损失，counts 核对正确数、组内正确数和被抢走的计数。比较只使用本轮同一轨迹内的终点。
- [原统计约定](../transfer_competition_v160/reproduce_zh.md)继续适用。普通训练与 v159d 仍记为 base 和 joint_net，原 v160 为 bridge，主分支为 stable。配对 FOGO 来自 v160b 的独立视觉参照。gate 始终相对 base，[主分支增量](results/increment.csv)另以同流 bridge 等分支为对照。差值为 arm 减 reference。above、tied、below 是数值更高、相同、更低的组数。对部分差值给出按类序重抽的百分位区间，重复 20,000 次，保持相同类序的两种图像模型配对。所有比较使用未舍入数值。
- [动作汇总](results/actions.csv)中 degrees 为接受的单侧角度上限总和，relative 是最终附加动作相对 v159d 入口位移的范数比。该表仅给出最终通过的动作或回退，attempts 在这张表里为最终记录数。真实尝试和迭代次数见[逐步明细](results/steps.csv)。其中 degrees 是累计角度上限，iteration 自一开始，accepted 表示当前迭代是否采用了某个有限步，rms 为打乱或分配前幅度上限的均方根，zero 记录原始一致性权重为零的比例。min_gain 是原全幅尺度下最小一阶增益。完整候选记录在各流的 JSON 中。
- [分配汇总](results/allocation.csv)的 rms、zero 只统计第一轮，moves 是平均接受步数，multi 是实际采用两步或以上的轨迹数，angle 是平均累计角度上限。后续迭代根据各自当前位置重新计算方向，预算控制在同一矩阵、同一侧、同一次求解内成立。

完整训练需沿用[原 v160 的训练资源和挂载](../transfer_competition_v160/reproduce_zh.md)，新建空结果和缓存路径，保留同级源码和 v160b 参照。先在结果目录记录本轮起点，再用 `MODE=check LANE=0 bash start.sh` 执行数值检查，返回零后使用 `MODE=train LANE=0 bash start.sh` 形式的四路，LANE 取 0 至 3。原入口针对项目服务器 GPU 5，其他机器按实际环境调整。训练借用原程序的可选方向选择回调，原配置默认路径未改变。首次校验与恢复共用原始时钟，保留完整流级文件。四路正常结束后统一分析。
