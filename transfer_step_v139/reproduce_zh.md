# 复算与重演

在本目录运行以下命令。分析仅依赖 Python 标准库和本版六个公开结果文件，绘图另需 NumPy、Matplotlib。

```bash
python3 -B analyze.py
python3 -B plot.py
```

[逐条指标](results/paired.csv) 中 old 和 new 是两任务终点完整评价准确率，变化均相对同一训练起点的 base，单位为百分点。forget 等于第一任务末准确率减去 old，允许为负。within 只在旧组内预测。[分组汇总](results/summary.csv) 对训练轨迹等权平均。[判据结果](results/decision.json) 依据 [锁定协议](protocol.md) 计算。

[更新记录](results/steps.csv) 中 share 是实际通过写回的非零角度平面数占全部可配对平面数的比例。changed 为至少一个矩阵元素实际改变的步数。rejected 只统计最终整体回退。relative 为实际修正量相对原提案的范数比逐步均值。rounding 是本步全体矩阵写回修正与计划修正的残差相对原提案范数的最大值，包含被拒绝候选，不能作为每层奇异值的单独证书。new_change 和 worst 分别是已应用修正相对基础步的训练梯度内积总和和最大值。完整逐步断言在训练端执行，公开数据保留汇总。

[实际损失抽查](results/audit.csv) 在每条第二任务轨迹的第一步、中间和最后一步，对同一训练批次作两次前向。pre 为原提案，post 为本步校正后，difference 为后者减前者。linear 是经过裁剪的梯度内积，只解释符号，不直接比较量级。[时间记录](results/costs.csv) 是同一显卡上并行运行的各组任务二循环用时。主方案和消融包含三次抽查，基础对照无此开销。相对时长按各轨迹先取比值再平均。

## 从头重演

采用 [v138 的上游环境和资源准备方式](../transfer_online_v138/reproduce_zh.md)，不需要 v138 训练结果。复用其任务切分、首任务训练、批序和初始化。建立独立 cache 与 results，保持原始断言。使用 bash start.sh，MODE 先为 check，LANE 为 0。通过后用 MODE=train，LANE 取 0、1、2、3 并行执行，使用同一 start_epoch。新机器需要先适配存储挂载和可见设备。所有队列正常退出后再运行分析。只保存数值结果，不保存样本、权重、逐样本预测或梯度。
