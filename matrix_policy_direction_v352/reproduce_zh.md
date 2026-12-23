# 复算与训练边界

使用 Python 3.12 在本目录依次运行 `python -B analyze.py` 和 `python -B figure.py`，读取仓库已发布的阶段聚合结果。需要[直接移植的统计函数](../matrix_policy_transfer_v349/analyze.py)和[首颗种子的同起点比较](../matrix_policy_history_v350/results/)。[日程](results/schedule.json)中每条记录依次为训练种子、从 0 开始的阶段、更新规则、父状态。source 指前一实验的共同首学。不得把引用的控制组重复计为新训练。各项定义与[预定方案](protocol_zh.md)一致。

- [逐段汇总](results/windows.csv)中 version 与 source_id 指向各自目录下的原始分段记录。slot 是复算时在每颗种子内排列的条目号。首阶段只执行一次，汇总展示时可供四条路径引用。[按初值的比较](results/initial_states.csv)只反映固定策略在同一初始状态集合中的差异。
- [按种子](results/seeds.csv)和[分组均值](results/summary.csv)中 start、end 为两次切换后首末 200,704 个环境步的在线完整回合回报等权均值。terminal 为最后一次评测的三个地面等权回报。terminal_old 只在前两个地面平均，terminal_new 只看最后一种。terminal_drop 为旧地面各自第一次学完到终点的净下降均值，正值代表丢分。mean、old_drop 则分别是两次切换对应的整段训练回报、当次旧地面净下降的等权均值。
- [转向统计](results/direction.csv)与[逐矩阵结果](results/layers.csv)依次列出退化、候选写回无变化、长度或一阶功偏差过大、二次上界未通过、实际采用的次数。relative_turn 为写回差的累计能量除以相同状态下只投影的更新能量后开方。history_reduction 衡量同样的两步在历史二次型上的相对下降。两个误差峰值只对通过的更新统计，未通过则直接使用相同状态的无历史写回。
- [检查](results/checks.json)使用与正式训练无关的随机源，核对五种矩阵形状及零梯度、零提议、无历史、梯度平行等情形。对照用双精度直接计算写回后的两侧历史代价。有限的抽样检查不构成浮点计算证明。

训练时沿用 [v349 的仿真与运行约束](../matrix_policy_transfer_v349/reproduce_zh.md)。只有同一实验原始起点的 [v350](../matrix_policy_history_v350/reproduce_zh.md) 已经结束且对应首学状态可用时，才用本目录的 `bash start.sh` 启动。自己的状态在每段末保存到独立目录。模型和统计可由相应前序代码重训生成。有限精度的物理引擎、随机流和采样时序可能造成重训差异。运行不保存旧样本。公开结果不含模型、上游 XML、编译缓存或 Python 依赖包。
