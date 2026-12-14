# v166　复算与运行

## 只复算公开结果

在本目录运行 `python3 -B analyze.py`。脚本先检查六对是否齐全、类序与种子是否对应、两阶段步数和分支集合是否一致。对照 [v165 原始结果](../transfer_matrix_v165/results) 的首任务与 joint 终点评分须逐项一致。Muon 读取 [v165b 同配对的原始记录](../transfer_matrix_v165b/results)，无历史最大分差资料的字段留空。复算只需 Python 标准库。

- `results/streams.csv` 保留各类序原始值。`old_lost`、`new_lost` 为组内正确率减二十类正确率，分母是整个对应组。`old_cross`、`new_cross` 包含组内本来就分错的样本。
- `results/summary.csv` 为跨类序均值和样本标准差。`effects.csv` 是每组的有向差值，`contrasts.csv` 给出均值、样本标准差、正负差计数和逐一剔除任一类序后的均值范围。列名 `wins` 指数值严格为正的次数，遗忘和耗时正差代表变差。
- `results/decision.json` 中的 `original_gate` 为对 Muon 的原门槛，`recovery_gate` 为对 joint 的新任务恢复判据，`joint_decision` 还要求平均遗忘小于 Muon。按配对而非层、样本或步数计算。
- `results/diagnostics.csv` 分开报告有历史矩阵和无历史矩阵的转向比例、相对原始步的范数比、变化幅度和一阶下降误差。stretch 分支本来就允许改变一阶下降量。first 及 moment 的原始信息在逐组 JSON 内。
- `results/check.json` 记录双精度谱变换与奇异值分解的离线核对，以及固定合成梯度下九个单精度更新的兼容性验证。计时含各实现自身的监测开销。外部对照采用即时执行，内部续训使用固定图，不能从表格直接推出同实现加速比。

## 重跑训练

保留 [v163](../transfer_matrix_v163/reproduce_zh.md)、[v164](../transfer_matrix_v164/reproduce_zh.md) 和同级训练依赖。将源码和 `lock.json` 放入全新的同级目录，按原环境挂接 CIFAR-100 训练集，执行 `JOB=check bash start.sh` 及 `JOB=train bash start.sh`。脚本只适配原部署环境。换机器时需替换场地路径、Python 环境和 GPU 选择，保留确定性设置、训练数据划分和限额。不要在含有现成结果的目录重启，训练程序会跳过写入完成的配对。

[训练入口](train.py) 加载 [配对流程](engine.py) 和 [矩阵更新](rule.py)。单卡依次训练。每组 T1 540 步，T2 7 × 495 步，六组共 24,030 次更新。每次 T1 的最后额外测量 96 个训练微批次，不更新参数。旧数据只用于边界前测量和独立评估。性能仅基于现有的 CIFAR-100 两任务开发划分。
