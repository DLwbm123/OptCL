# v167d　复算与复跑

保留仓库目录结构，在本目录运行 `python3 -B analyze.py`，只需要 Python 标准库。分析调用 [v167 汇总](../transfer_matrix_v167/analyze.py) 和 [配对图](../transfer_matrix_v167/plot.py)，对照沿用 v167 的旧记录。[分数和损失](../transfer_matrix_v167/reproduce_zh.md) 与 [去均值反事实](../transfer_matrix_v167c/reproduce_zh.md) 沿用原定义。

两个交错子序列的统计均来自同一训练轨迹。`counterfactual.csv` 的 `target_fraction` 表示相对作用目标占初始半径的比例，`mid_length` 为两个未缩放差方向的平均向量长度。`mix` 为最小范数点的凸组合系数。`endpoint` 是解落在线段端点的启用步比例。`direction_cosine` 为两个差向量的余弦，`saddle_error` 为两端点与最近点的最小内积与最近点平方范数之差的绝对值。以上量在启用的步上求均值。

同级依赖和运行环境见 [v167](../transfer_matrix_v167/reproduce_zh.md) 和 [v167c](../transfer_matrix_v167c/reproduce_zh.md)。在空结果目录配置原数据与同一系列起始时间，先执行 `JOB=check bash start.sh > check.log 2>&1`，通过后执行 `JOB=train bash start.sh > train.log 2>&1`。T1 重新训练并记录两份统计，T2 的六条续训路径使用同一起点。`reuse` 仅用于分析时复用同组参照。
