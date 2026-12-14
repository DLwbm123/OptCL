# v166b　复算

在本目录运行 `python3 -B analyze.py`。复用 [v166 汇总器](../transfer_matrix_v166/analyze.py) 和 [配对定义](../transfer_matrix_v166/reproduce_zh.md)。首任务分数按分支在 `first` 与 `alternative` 之间选取。前者对应 joint、second_only，后者对应 null、first_only。额外的 `triggers.csv` 给出每个阶段 21 个矩阵中实际触发的个数，`counterfactual.csv` 记录只用于解释的组均值移除结果。原始 JSON 还记录每个形状组的响应特征值。

复现训练需保留 [上游目录](../transfer_matrix_v166) 及它使用的同级依赖。在新的同级实验目录放置本轮源码和锁定参数，按既有环境挂接训练集，再执行 `JOB=check bash start.sh` 和 `JOB=train bash start.sh`。每个配对执行 2 × 540 加 4 × 495 步，六组共 18,360 次更新。[数值检查](check.py) 在随机旋转的矩阵上测试孤立弱方向、历史已占用的方向和零梯度三种情况。上一步使用的特征分解和正交化只在每个任务的观测窗口结束时调用一次。前 32 步用即时执行，收缩分支此后才捕获固定图。

[矩阵规则](modes.py) 的修正误差与转向前后的基础谱律误差分别记录。`diagnostics.csv` 给出原谱律与历史转向的统计，`triggers.csv` 给出附加步的实测误差。`max_step_ratio` 是附加步范数除以该矩阵原提议范数的最大值，不能把其倒数理解为准确率。读出层偶然触发不代表所有网络都受益。
