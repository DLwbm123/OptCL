# v167e　复算与复跑

在仓库本目录运行 `python3 -B analyze.py`。保留 [v167b](../transfer_matrix_v167b/reproduce_zh.md) 的逐对 JSON 和 [v167](../transfer_matrix_v167/reproduce_zh.md) 的同级依赖与参照。先验证全部配对、复跑的 oblique 终点与 v167b 相同，再生成与 v167 口径一致的均值、区间、诊断和图。`mechanism.csv` 的 `sketch_coverage` 只描述前 32 步实际位移的随机投影在受保护基中的覆盖。`current_rank` 是当前基列数。研究用代码每条路径均构建所有对照草图，`basis_bytes` 只计窗口后使用的当前基与两个预计算因子。

训练之前用原 v167 训练流程重建 T1 边界检查点，准备原数据链接和同一系列的起始时钟。与 v167b 一样，在空结果目录依次执行 `JOB=check bash start.sh > check.log 2>&1` 和 `JOB=train bash start.sh > train.log 2>&1`。没有使用仿射梯度的弱响应分支。
