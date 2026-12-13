# 复算、运行与记录口径

在本目录依次运行以下命令。复算使用 Python 标准库，绘图需要 NumPy 与 Matplotlib。数值检查和训练还需要 PyTorch、SciPy 的 HiGHS 线性规划器及 [v148 的运行环境](../transfer_balance_v148/reproduce_zh.md)。

```bash
python3 -B analyze.py
python3 -B tradeoff.py
python3 -B plot.py
python3 -B check.py
```

[固定设置](lock.json)给出三组新类序与种子、九条流、十个分支、离散求解和判定条件。训练需在同级独立工作目录准备当前脚本和配置，建立指向 v135 的 external.py、data、resources 的只读资源链接，并保留同级语言资源、共享环境及各代依赖。建立空的 results 和 cache 目录，避免复用已存在的配对文件。先以 MODE=check、LANE=0 运行 bash start.sh，检查退出为零，再以 MODE=train 运行同一脚本，LANE 分别取 0、1、2、3。四个进程共享同一起始计时和相同的设备，训练脚本按 lane 处理互不重叠的流。运行环境记录在 [environment.json](results/environment.json)。

第一次任务训练末按原有协议生成初始开发读数，仅供报告。分组统计使用该任务的拟合集，训练第二任务后不再用旧拟合样本。任务二的方向由任务一汇总、边界参数、当前拟合面板和一半新留出面板生成。候选锁定后，才用旧开发集计算第二任务终点的诊断梯度和各分支分数。各个分支共享一条训练轨迹，未在隐蔽的旧开发梯度上调参。只读数据加载器可访问项目已有数据，实验没有额外保存旧样本或逐例输出。

- [逐流分数](results/paired.csv)每行一个流与一个分支。old 和 new 是开发集，risk 是用于决策的新任务面板，check 是独立检查面板。within 表示只在本组比较。cross 表示正确标签战胜所有组外候选，vs_old 表示仅与旧标签比较，outside 沿用旧代码表示最高分落在两个已见任务之外。这里的 cross 与 v154 汇总表中的组间失分口径不同。restricted 仅比较两组已见标签。各列均为百分数，ce 为完整交叉熵。
- lost、won 的分母是整个对应面板。in_only、out_only、both 把原先全输出正确后翻错的样本分成仅组内失守、仅跨组失守、两者都失守。delta 是相同流相对普通训练的变化。target_gain 是只读旧组内梯度对实际写回的一阶预测下降。
- [汇总](results/summary.csv)对每条流等权。avg 表示新旧两项完整准确率的均分。joint 要求两项都严格改善。[配对差](results/contrasts.csv)为主方案减对照，larger 是差值为正的条数，交叉熵和翻错率均越小越好。[判定](results/decision.json)给出全部判据。
- [余弦逐流表](results/cosines.csv)记录完整梯度和可旋转切向分量，参照为锁定后计算的旧开发集组内交叉熵梯度。[对照](results/alignment.csv)中 higher 统计主方案大于该行方向的条数。[求解结果](results/solver.csv)按已检查的浮点提议记录，accepted 表示是否采纳，actual 是最终写回权重与普通终点之差的范数。lower、upper 是离散求解上下界。
- [开销](results/resources.csv)中 bytes 为主方案数值载荷，full_bytes 为静态稠密汇总大小，均不含模型、任务切换快照、工作区与对象开销。energy 是各类秩一近似的保留能量比例再平均，采用量化向量前的幅度。weight_move 是动态与静态类别权重的总变差距离。prior_mae、forecast_mae 对照旧开发集当前类别分差，与旧拟合样本不同，差异包含分布抽样误差。choose_seconds 包含全部方案，peak_mib 为单进程 PyTorch 分配峰值。

[取舍表](results/tradeoff.csv)、[线性权重区间](results/weights.csv)和[方向互补诊断](results/complement.csv)均属事后分析。取舍表按总体、架构和类序分开。权重表的 lower 和 upper 是九条流均值下旧分权重的闭区间，空白表示不存在使本行不低于参照的权重。all 表示同时与全部分支比较。互补诊断中的 extra 表示 memory 减 split。上述三个表都不改变预先声明的结果。

公开数据为流级与模型级统计，不含旧输入、训练权重、样本标签序列、逐样本输出或旧梯度。
