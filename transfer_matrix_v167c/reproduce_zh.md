# v167c　复算与复跑

本目录运行 `python3 -B analyze.py`。需要同级目录中的 [v167 汇总](../transfer_matrix_v167/analyze.py)、[绘图程序](../transfer_matrix_v167/plot.py) 及逐组记录，外部参照路径与 [v167](../transfer_matrix_v167/reproduce_zh.md) 相同。复算只用 Python 标准库，校验阶次、类序、初分和原方法终点后打印判据，写入各对结果和诊断。

- `counterfactual.csv` 中 `old_offset` 和 `new_offset` 分别是在旧样本和新样本上，新组输出的均值减旧组输出均值。这里的 `separation` 是这两个均值之差，与 `streams.csv` 中基于各组最大分数的同名指标区分。`centered_*` 为组内移去均值后的评价，只用于归因。
- `active` 为全程中启用弱方向的步数占比。`weak` 和 `initial_weak` 分别为新旧阶段的弱方向能量。`cosine`、`gap` 记录新旧两个归一化估计的内积与距离。`progress_error` 是对未加方向修正的本步提议的最大相对一阶误差，`row_error` 检查修正中各行与行均值的偏离。
- `moments.0.trace_bytes` 为首阶段附加跨任务状态。读出旧行是模型本有的冻结参数。`action.state_bytes` 反映本次实现分配的累计响应张量，含共用接口预留空间。

训练前保留同级依赖并准备原训练集 `data` 链接，按 [v167 环境](../transfer_matrix_v167/reproduce_zh.md) 准备新运行目录与同一系列起始时间。先执行 `JOB=check bash start.sh > check.log 2>&1`，通过后执行 `JOB=train bash start.sh > train.log 2>&1`。本轮需要重放 T1 的**训练过程**以记录优化器统计，T2 更新没有读旧训练数据。`results` 内已有完整记录的配对会跳过。
