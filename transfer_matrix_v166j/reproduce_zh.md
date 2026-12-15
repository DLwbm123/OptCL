# v166j　四种方法的复算与复跑

## 复算

保留本仓库目录结构，进入本目录，先运行 `python3 -B analyze.py`，然后运行 `python3 -B plot.py`，仅需 Python 标准库。第一步从 [v166g 原始记录](../transfer_matrix_v166g/results)、[v166i 原始记录](../transfer_matrix_v166i/results) 和本目录的 [Adam 记录](results) 读取各自 T1 和 T2 的成绩。核对 24 个类序、种子、实际类别、开发划分、训练步数、Adam 超参数和 v166i 中已有的三行逐对指标，再写出下列文件。

- [逐组读数](results/streams.csv) 与 [方法汇总](results/summary.csv) 中，`adaptive` 为 v166g。`old` 和 `new` 是最终联合预测的旧类与新类准确率。`avg` 为两者平均，`af` 为各自 `t1` 减 `old`。`old_in` 与 `new_in` 只在真实组内进行评测，用于诊断。`old_lost` 与 `new_lost` 是对应组内分减联合分。
- [逐对差值](results/effects.csv)、[配对汇总](results/contrasts.csv) 和 [区间](results/intervals.csv) 的方向都是 `arm` 减 `ref`。`positive` 表示数值为正，遗忘降低看 `negative`。配对区间沿用 [原始重采样实现](../transfer_matrix_v166e/analysis.py)，抽取 20,000 组整对索引。`both_up` 为旧类和新类同时提高的配对数。
- [判定](results/decision.json) 复核相对 FOGO 的原有补充比较。对 Muon 和 Adam 只给辅助分析，不引入新的主方法选择。第二步从逐对差值生成 [配对散点图](results/tradeoff.svg)。

## 复跑

运行环境、CIFAR-100 训练集和预训练模型沿用 [v163](../transfer_matrix_v163/reproduce_zh.md)，其余三种方法见 [v166g](../transfer_matrix_v166g/reproduce_zh.md) 和 [v166i](../transfer_matrix_v166i/reproduce_zh.md)。保留同级代码依赖，在新建的同级工作目录准备 `guard.py`、`start.sh`、`train.py`、`lock.json`、两个分析脚本以及指向已有训练数据的 `data` 链接。按部署环境核对 GPU、缓存路径和系列预算。执行 `JOB=train bash start.sh > train.log 2>&1`。原目录存在已完成的逐对记录时会跳过这些记录。

每个阶段按 [v165b](../transfer_matrix_v165b/train.py) 设置并重新创建标准 Adam。实际学习率由 `adam_rate` 决定，`rate` 是共享矩阵模块的加载参数。两任务都走 [同一训练循环](../transfer_matrix_v163/train.py) 和 [同一竞争评估](../transfer_matrix_v166/engine.py)。完整训练后执行上述复算命令。
