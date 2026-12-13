# 如何核对旧损失变化

进入本目录执行 `python3 -B analyze.py`。脚本只使用标准库，读取 results 下八个 pair 文件和同库 [v131 记录](../transfer_direction_v131/results)，核对每个模型的种子、选择、两个端点分数和损失，然后生成 [summary.csv](results/summary.csv) 和 [decision.json](results/decision.json)。逐条日志里的 checks 表示 [重演程序](run.py) 已核对训练步数、首次分数、选择过程和约束。用已发布的聚合记录复算时无需原模型，不能据此独立验证参数逐位一致。

## 如何读方向与误差

每个方向导数都已经乘入实际采用的步长，正数表示预期沿此方向损失增加。正负翻转按 [顺序](protocol.md) 记录，第一次命中只考虑到 all_classes 为止。end_slope 使用补偿后的参数，不是事前预测。实际变化 finite 用反传时的两次前向求差，loss_change_original 用原记录求差。未归一化的方向导数可按相邻两项之差分解。这个附加的算术核对只用于解释，不增加判据。

$$
\Delta F = \text{train} + \text{sampling} + \text{generalization}
+ \text{precision} + \text{displacement} + \text{competition} + \text{remainder}.
$$

|列名|如何计算|
|---|---|
|train|原任务四组原始训练梯度均值在实际补偿方向上的内积|
|sampling|策略模型把奖励采样换成同一批初态的精确期望后，内积的增量|
|generalization|同一位置从训练样本切换到开发样本后的增量，包含两批样本组成差异|
|precision|图像前向由 FP32 换为评价精度后的增量|
|displacement|同一开发目标，模型位置从任务一末端移到补偿起点后的增量|
|competition|图像旧样本交叉熵从旧十类改成全部二十类后的增量|
|remainder|完整步的实测变化减起点处实际评价目标的一阶预测，含非线性及数值误差|

不涉及的切换记零。unit 的单位化改变尺度，只检查方向，不与原单位的项相加。以上恒等式依赖选取的比较顺序，各项可能相互抵消，不估计独立的因果贡献。自动微分在混合精度下给出反传使用的梯度，不能把离散舍入当成光滑函数。

## 从初始化重演

保留同库的 v130、v131、v104、response_optimizer 及 [v131 依赖](../transfer_direction_v131/reproduce_zh.md)，工作目录的 data、resources 指向与 v131 相同的只读路径。启动脚本沿用原环境的完整性检查，包括检查分割资源是否存在。本轮不载入分割数据。使用全新工作副本，先确认 [服务器启动参数](start.sh) 与挂载、设备、离线环境匹配。执行 `bash start.sh`，保留首启时钟与完整结果以便故障恢复。退出码为零且收到八个 pair 文件后，将其置于本目录的空 results 子目录，再执行上述复算。要求相同初始化、运算精度和确定性设置。若硬件或依赖导致重演检查失败，先定位差异，不修改原记录。
