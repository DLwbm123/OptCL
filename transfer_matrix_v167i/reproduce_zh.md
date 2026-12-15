# 复算与重跑

[原始冻结提交](https://github.com/DLwbm123/OptCL/commit/b1356176c6780ad719199099cd4d3f87cf6a5aa7) · [矩阵计数修复](https://github.com/DLwbm123/OptCL/commit/81fc38901aae02472d90fa722e09b842d54aad95) · [两类检查的说明](checks_zh.md) · [更新公式](method_zh.md) · [测量方案](protocol.md)

## 只复算分数

在包含全部结果的本目录中用 Python 3.11 或更高版本执行 `python3 -B analyze.py`。仅依赖标准库，不需要训练数据、模型或 GPU。程序强制要求全部 16 条原始记录齐全，验证每条 10 个阶段、每个阶段 600 次更新、输入组、冻结行、末轮分类计数、组别混淆矩阵和 9 次交接。分析使用整数计数与有理数，汇总表最后舍入。

- `record-p-a.json` 中，`p` 为对应架构编号乘四加配对编号。架构顺序和四个类序与训练种子见 [lock.json](lock.json)。`a=0` 对应主方法，`a=1` 对应 FOGO。只含聚合量。最终的 `class_hits` 按任务到达顺序列出各类别正确数，原始类别映射见 `classes`。
- `cells.csv` 是下三角的所有阶段与任务组计数，`stages.csv` 是逐阶段概览。`streams.csv` 与 `summary.csv` 给每条序列及按架构、方法汇总的指标。`acc` 是最终百类准确率，`af` 为前九组各自历史峰值减最终值的平均，`plasticity` 为十个对角元素均值，`last` 为第十组终点。
- `effects.csv` 为同流主方法减 FOGO，`contrasts.csv` 报告均值、样本标准差、最小值、最大值和胜平负。`low` 与 `high` 为四次差值的极值，不表示置信区间。遗忘和净失越小越好。`margins.csv` 报告按类序或按种子分组后的差值。`decision.json` 对两个模型分别判定，不汇总为更多独立样本。
- `transfers.csv` 为每对的交接统计、一阶约束和累计投影误差。`cost.csv` 的 `minutes` 只含训练循环和退出统计或冻结。`elapsed_minutes` 另含循环外及评估时间。`state_mib` 为前九个退出点交给下一任务的数值状态最大值。它不包含模型、当前优化器工作区或 CUDA 图。`peak_mib` 是该进程训练及边界阶段记录的 PyTorch 已分配显存峰值。设备、并行负载及图执行方式不同，训练耗时只作描述。

## 从头训练

新建空结果目录，保留仓库相对关系与 [v167 训练环境](../transfer_matrix_v167/reproduce_zh.md)。使用同一份 [图像权重和映射](../transfer_pilot_v130/classification.py)、[参照代码](../cifar100_reference_v36/adapter.py) 和 [模型配方](../transfer_spectrum_v134/reproduce_zh.md)。准备已有 CIFAR-100 Python 数据文件 `data/train`、`data/test`，DeiT-Tiny 权重 `resources/weights.safetensors`，以及项目现有预训练 ResNet-18 与上游 FOGO 工厂。均可只读链接，不将数据、第三方源代码或模型写进结果。

部署入口沿用实验机的挂载、环境和显卡选择约定。其他环境需相应配置。训练前设置 `start_epoch` 与 `stop_epoch`，分别为实际第一次启动和绝对停止时间的 Unix 秒。原轮次从系列起点共用 20 小时上限，另设本次四小时上限并为收尾预留时间。原记录的计数修复没有重置时钟。

```bash
DEVICE=6 SLOT=0 JOB=check bash start.sh > lane0.log 2>&1
DEVICE=6 SLOT=1 JOB=train bash start.sh > lane1.log 2>&1
python3 -B analyze.py
```

需要多进程时，对每个进程给不同的数字 `SLOT` 及同意使用的 `DEVICE`。每个完整配对使用文件锁，先认领的设备写入编号，同一对的两种方法只能在该设备运行。成功轨迹按文件原子落盘，重试时跳过。若复用已有结果目录，必须保留原时钟与设备绑定，不能在同一目录更换设计。正式运行期间不执行分析，不对部分分数选型。
