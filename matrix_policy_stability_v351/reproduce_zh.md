# 复算和执行

在本目录执行 `python -B analyze.py` 及 `python -B figure.py`，读入五条轨迹的聚合记录，生成[逐批数据](results/batches.csv)、[各窗口结果](results/windows.csv)、[完整与残段记录](results/summary.csv)和[学习稳定性图](results/diagnostic.svg)。`common` 只保留五组都有的批次。`partial` 表示结果在结束前中断，未设独立终点评测。分析仅需 Python 3.12 和相邻目录的[回合汇总函数](../matrix_policy_transfer_v349/analyze.py)。

每个采样批有 2,048 条当前策略交互、160 个小批更新。每个回合按结束步分组。窗口没有完整回合时回报为空。各列的解释如下。

- `kl` 是对当前批次各次更新中 $r-1-\log r$ 的平均，$r$ 是策略概率密度比。`clipped` 为 $|r-1|>0.2$ 的比例。`action_cost` 是在线完整回合的未截断动作平方代价均值。`eval_return` 仅用于单列独立评测。
- `over` 和 `first` 分别给出梯度范数在限幅前超过 $10^9$ 的次数和首次发生的更新步，步数从 1 开始。direct 仅记录，其他四组按[原代码](https://github.com/shibhansh/loss-of-plasticity/blob/3138c5556859e0e2918d40f113b40699b6575cfa/lop/algos/rl/ppo.py)对全部参数一起缩放。该限幅与 PPO 比率裁剪位置不同。
- 分组更新量为 $\sqrt{\sum_t\sum_{p\in S}\|\Delta p_t\|_F^2/(T\sum_{p\in S}|p|)}$，分母统计窗口内更新次数和组内参数元素数。$\Delta p_t$ 用 FP32 存储前后的差分。向量包括偏置，策略还包括高斯的对数标准差。没有把策略与价值标记交给优化规则。

训练复用 [v349 的资源与模拟器](../matrix_policy_transfer_v349/reproduce_zh.md) 和相同的初始时钟。启动入口为 `bash start.sh`。首次前向之前用其他初始化的网络验证四次连续合成梯度下所有分组的真实写入与对应原优化器一致。单进程依次运行五条短轨迹。[异常分支](diagnosis_zh.md)按实际留存结果单列，故障后只执行尚未运行的组。恢复材料不含训练样本。
