# v146　复算和输出

本目录运行 `python3 -B analyze.py` 从九份 pair 记录复算，只用 Python 标准库。`python3 -B plot.py` 需要 Matplotlib 和 NumPy。训练沿用 [v144 环境](../transfer_transport_v144/reproduce_zh.md)。在新的运行目录准备相同只读入口和空输出目录，先通过 `MODE=check LANE=0 bash start.sh`，再以 MODE=train、LANE 0 到 3 执行四个队列，保留原始计时。

[小矩阵检查](check.py)用真实 Adam 和 AdamW，在多个时点撤回权重或同时撤回第一矩，随后停止引入新修正、继续普通更新。双精度下逐步检查 $W-R$、$m-P$ 与共用梯度的独立参照优化器是否一致，检查二阶矩及两次读数后恢复的权重。正式开发训练使用单精度状态，仍有舍入误差。

- [每流结果](results/paired.csv) 含全部可见类别或全词表的准确率，inside 为任务内判别，delta 为相对同流基础训练的变化，r 和 p 为末端两个记录的范数。耗时包括诊断及同卡调度。
- [触发记录](results/schedule.csv) 含前后半程的触发率和与平移对照不同的时点。before_ce_gap 为检查时现权重与撤回候选的平均交叉熵差。after_ce_gap 为采取决策后相对撤回候选的平均差，avoided 为当场避免的增量，ledger_mib 只计额外两个 FP32 记录。
- [后验分解](results/post.csv) 的 removed 为以 $W-R$ 重算的分数，direct 为实际分数减 removed，feedback 为 removed 减基础训练分数。后两项相加等于实际变化。这些分数未参与训练或选择。
- [模型分组](results/summary.csv)和[判断](results/decision.json)均按流等权。触发判断只用新训练批次。未使用预留样本、旧训练样本或开发和正式测试答案选择动作。
