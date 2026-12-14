# v166f　复算和内存说明

本目录执行 `python3 -B analyze.py`。它使用 [v166e 分析代码](../transfer_matrix_v166e/analysis.py)、[上游配对记录](../transfer_matrix_v166c/results) 和标准库。`decision.json` 对应准确率与遗忘，`mechanism.json` 对应真实历史、随机基、固定权重、平均权重和转向的消融。不能用前一项代替后一项。

- `allocation.csv` 按每对分别汇总 20 个持久矩阵和一个无左侧历史的新增读出矩阵。每个原始 JSON 的 `allocation` 中保留逐矩阵量。`ratio` 是实际投影能量与随机基期望的比，`t` 与 `t_sd` 是单个矩阵的时序均值与总体标准差，`above` 是能量比超过 1 的步数比例。
- `progress_before`、`progress_after` 是分配前后投到该右侧基的有符号下降量占全矩阵原始一阶下降量的比例，分配后数值在历史转向前测量。random 使用自己的随机基。该比值可能落在零与一以外，不能直接解读为损失或正确率。
- [矩阵代码](allocation.py) 分别维护原始写回的左侧草图和提议的右侧草图，前者由 v163 的实现写入。T1 可以丢弃右侧随机探针与累加器，T2 仅存右侧正交基。新增字节在每组 `moments.0.input_bytes`，合计在 `first.csv`。研究用统计和外层对照的数据副本单独占用显存。matched 直接使用真实历史分支跑完以后产生的同一矩阵平均量，不具备在线部署条件。
- [数值测试](check.py) 对齐输入子空间及其正交补，核对能量、旋转坐标不变性、加权极小点与下降量。训练中每个矩阵另外检查有限性与局部进展。计时包含记录统计的操作。

保留 [训练依赖与环境](../transfer_matrix_v166/reproduce_zh.md)，将本轮脚本及锁定参数放入新的同级目录，挂接原 CIFAR-100 训练数据，执行 `JOB=check bash start.sh` 和 `JOB=train bash start.sh`。在原目录复跑会跳过已有配对。
