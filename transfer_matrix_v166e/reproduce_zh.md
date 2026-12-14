# v166e　复算和训练

进入本目录运行 `python3 -B analyze.py`。所需的 [v166c 记录](../transfer_matrix_v166c/results) 与 [v166 汇总工具](../transfer_matrix_v166/analyze.py) 应保留在同级目录。新分支在每组原始 JSON 中按 `origin` 指向对应的 `starts` 及 `moments`。计算遗忘时逐一匹配该分支自己的初分。外部对照与复用的内部对照也按相同类序、种子、类别和开发划分匹配。

- `first.csv` 逐组列出首任务结果、是否启动谱分配、近似阶数、边界测量和第一任务一阶误差。`diagnostics.csv` 按 T2 矩阵类型统计。
- `streams.csv`、`effects.csv`、`contrasts.csv`、`intervals.csv` 沿用 [同一配对与重采样口径](../transfer_matrix_v166c/reproduce_zh.md)。交互作用计算两个有向差相减，表中 `interaction` 相对 `zero` 仅作记号。
- `high` 和 `early` 都与 spread 比较。前者只改变第一任务近似阶数，后者只改变第一任务的谱分配。uniform 的两个阶段使用完全相同的无历史基础矩阵更新。[代码](phases.py) 在 T1 的原生参数写入之前应用同一 [谱分配函数](../transfer_matrix_v166/rule.py)，后续草图仍使用实际写回量。unturned 是 T2 的无转向消融，为公平诊断沿用相同的 T1 及边界测量，计时不表示独立部署该消融的最小代价。

复跑需准备上游 [训练环境](../transfer_matrix_v166/reproduce_zh.md)。在新的同级目录放置本轮代码与锁定参数，挂接训练集，执行 `JOB=train bash start.sh`。运行时只读取原数据和模型，复用的参照在分析时才加载。
