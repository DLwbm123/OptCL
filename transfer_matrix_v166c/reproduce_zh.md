# v166c　复算与训练依赖

本目录执行 `python3 -B analyze.py`。只使用标准库。先执行 [v166 逐组核验与汇总](../transfer_matrix_v166/analyze.py)，再以相同的成对随机索引对各指标给出 [区间](results/intervals.csv)。`positive`、`negative` 分别是差值为正、为负的组数。`both_up` 为旧分和新分同时上升的组数，在同一对比的各行重复。按从小到大排列的 20,000 个自助均值，第 501 和第 19,500 个数作为中间 95% 的端点。每个配对的旧组和新组各有 500 个开发样本。

[入口](train.py) 引用 v166 一份实现。复现时保留同级 [v166](../transfer_matrix_v166/reproduce_zh.md) 及其上游、[外部参照](../transfer_matrix_v165b/reproduce_zh.md) 的同级依赖。配置预训练权重与已有 CIFAR-100 训练集，准备部署环境中的独立空结果目录后执行 `JOB=train bash start.sh`。原环境专用启动脚本需在其他设备上按实际部署调整。结果文件按类序原子写入，每一对包括五个内部终点和同次独立训练的 Muon 两个阶段。

`ms` 是去掉前十步后的优化器调用时间中位数，`seconds` 是任务二训练用时，另列任务一用时和任务二进程内 PyTorch 峰值。内部方法的边界微批次测量时间另存于 `moment.total_seconds`，外部参照不做此测量。内部任务二使用固定图，外部为原即时执行。
