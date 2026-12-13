# 数学与复算说明

沿用 [v136 的旧模型软目标、旋转平面与选角检查](../transfer_guard_v136/method_zh.md)。只替换保护导数及其预算。

记新样本分数为 $z$，真标签为 $y$。用

$$
B(x)=\log\sum_{j\ne y}\exp z_j-z_y
$$

代替交叉熵来计算旋转方向。由于 $CE=\log(1+\exp B)$，有 $\nabla CE=(1-p_y)\nabla B$。直接平均 $\nabla B$ 去掉了正确类别高置信时的衰减，仍然允许不同样本相互抵消。

$b$ 为新任务平均 $B$ 对各旋转平面角度的导数，令 $s$ 是平面的符号向量。最大的一阶下降幅度为 $\|b\|_1$，主方法选择满足

$$
b^\top s\le -0.1\|b\|_1
$$

的符号。乘子搜索沿用 [v136 的可行侧解](../transfer_guard_v136/solve.py)。plain 的系数为零，区别于 v136 中 plain 移除一阶约束的设置。两轮实际检查都使用原始交叉熵和正确数。角度回退至零时没有实际变化，不能解释成兑现了导数预算。

## 复算统计

在本目录执行 `python3 -B analyze.py`，除 Python 标准库和本轮 results 的逐流文件，还需要 v135 和 v136 的公开记录及 v136 分析脚本。程序检查两轮使用同一原点和检查面板分数，核对每条导数约束，并将跨模型判据和相对上一轮的额外条件写入 [decision.json](results/decision.json)。[统计字段说明](../transfer_guard_v136/reproduce_zh.md)沿用上轮。执行 `python3 -B plot.py` 可用 NumPy 和 Matplotlib 重绘分流结果。

重演需先完成 v136 的数据分流。将两个类序的四个新训练子集只读链接到 private 目录，入口资源与挂载同 v136。建立 cache 和 results 目录。用 MODE=check、LANE=0 运行 bash start.sh 作数值检查，再并行执行 MODE=plan 的 LANE 0 至 3。全部完成后以 MODE=judge 运行同样四条队列。共享首启时间。选向只读新样本、参数端点及固定资源。服务器不公开权重、输入和逐平面决策。
