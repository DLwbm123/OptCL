# v169 复算与部署

## 离线复算

在本目录使用 Python 3.11 或更高版本。统计复算仅需标准库。按顺序执行

```bash
python3 -B analyze.py
python3 -B cohort.py
python3 -B choose.py
python3 -B decision.py
python3 -B figure.py
```

前两项也可接数字，只处理相应阶段。后三项依次需要开发对照完整和复核记录完整。所有计算读取逐阶段的整数正确数，配对差按候选减对照。`results/run-N-M-P-A.json` 分别对应阶段、模型、该阶段的配对位置和更新编号。C、D 复用 A、B 的完整参照，CSV 中 `source` 保留实际训练阶段。累计运行数按 JSON 独立轨迹统计。

- `summary-N.csv` 为各架构和方法的均值及样本标准差。`streams-N.csv`、`cells-N.csv`、`curves-N.csv` 分别记录逐次训练、每组正确数、每阶段摘要。`paired-N.csv` 逐对比较，`contrasts-N.csv` 为均值和判据，`margins-N.csv` 分别按顺序与种子汇总。
- `old` 为非末任务的终点均值，`early` 是最早一半任务的终点均值，`first` 是第一个任务的终点，`learn` 为所有首学成绩的均值，`last` 为末任务。`aaa` 是各训练阶段已见任务平均表现的均值。遗忘 `af` 只看任务终点，含当前和最终阶段。与论文主表所用的训练中峰值分开。
- `within` 为已知每个样本真实组时的诊断正确率。`gap` 是组内正确、联合预测错误的样本占比。`group` 只看是否选对组，`newest` 只看是否预测为最新一组。`cohort-N.csv` 同时列出刚学完、学完下一个任务及终点的读数。最早组和旧任务分别保持相同分母。
- `step_pct` 为反事实修正平方和除以原提议平方和再开根，`length_pct` 为实际步长的同类比值，`progress_pct` 为持续矩阵一阶下降量的比值，`drop_pct` 为实际提议相对原生提议的局部代理下降比例。均以百分比表示。在仅匹配长度的干预中，`step_pct` 对应当步计算的候选修正，实际仅做缩放。`cap` 同样指反事实修正触及上限的比例。代理的定义见[单步](protocol.md)及[跨步](path_zh.md)。
- `paths-N.csv` 是每个出口和每一侧的实际路径平方和 `path`、净位移平方 `squared`、比值和差值。先在同一位置累加各矩阵能量再求比值。`positive` 是净位移平方更大的矩阵比例。`train_min` 为准备、训练和边界统计之和，`state_mib` 为交给后续任务的最大状态，`peak_mib` 为训练期间进程已分配峰值。并发运行的时间不用于独占加速比。

## 从头训练

保留仓库相对目录。沿用[前一版环境](../transfer_matrix_v168/reproduce_zh.md)和上游修订。为新实验准备独立结果目录。图像、模型和第三方源码不随结果分发。

1. 将 CIFAR-100 Python 版的训练文件映射到 `data/train`，DeiT-Tiny 的权重映射到 `resources/weights.safetensors`。PACS 的 `data/partition.csv` 和 `data/domains.npy` 分别来自[原准备流程](../pacs_gate_v16/prepare.py)的 `results/split.csv` 和 `cache/pixels.npy`。只按配置取训练、校准或确认图像。
2. [入口](start.sh)中的数据挂载、环境和预训练资源指向原部署。异机复现需按实际路径修改。首次运行在新目录记录同一对 Unix 秒 `start_epoch` 和 `stop_epoch`，后者为开始加 14,400 秒。[保护进程](guard.py)重试共用时限。
3. 每个阶段先用对应的 `ROUND` 和数字槽位运行 [check.py](check.py)，验证无误后按 `phaseN.json` 的每个 `slots` 项分配设备，进入[训练](train.py)。例如第一个阶段的数值检查和第一个工作进程分别为

```bash
DEVICE=6 SLOT=100 ROUND=0 JOB=check bash start.sh
DEVICE=5 SLOT=10 ROUND=0 JOB=train bash start.sh
```

4. 数值检查覆盖旧版写回、固定七类矩阵、低秩约束、稠密参考和图回放。C 以后另含路径对照。B 结束前发布的新程序保留了前两阶段使用的规则。正式复查时还可以使用各阶段实验前的 Git 版本。仅读取一次完整阶段，未完成的轨迹不计入均值。
