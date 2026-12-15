# v167b　复算说明

在仓库本目录运行 `python3 -B analyze.py`，通过标准库调用 [v167 复算逻辑](../transfer_matrix_v167/analyze.py) 和 [配对图生成器](../transfer_matrix_v167/plot.py)。保留 v166g、v166i、v166j 和 v167 的结果目录。[指标口径](../transfer_matrix_v167/reproduce_zh.md) 与 v167 相同。脚本核查同一 T1 的成绩和全部同组参照，使用本轮 24 个配对，未增加独立配对数。

复跑需要用 [v167 的训练入口](../transfer_matrix_v167/run.py) 重建同级 v167 目录内的 T1 边界缓存。缓存装载使用受限权重模式，并核查类序、训练种子、类别、划分和关键设置。保留 v167b 当前文件与同级依赖，挂接原数据，输出到空的 `results`。本轮沿用 v167 的 `start_epoch` 和保护设置。先执行 `JOB=check bash start.sh > check.log 2>&1`，再执行 `JOB=train bash start.sh > train.log 2>&1`。每个分支从完全相同的模型和历史状态出发。

[数值对照](results/check.json) 在双精度下与稠密约束求解比较，并检查新旧基重合、梯度位于当前子空间、零梯度等情形。`mechanism.csv` 的触发率、增量与范数统计只汇总第 33 至 495 步。`overlap` 是两个秩 8 基的平均平方余弦，`max_current_error` 是当前方向响应被改变的最大相对范数，分母为未修正的完整矩阵步范数。delay 和 length_current 不受两项约束同时成立的限制。梯度一阶约束不适用于 length_current。
