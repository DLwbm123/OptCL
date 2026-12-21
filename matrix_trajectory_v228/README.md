# v228　历史方向估计与带误差界的矩阵优化器

默认使用 **Full**，可配合 PyTorch 的标准反传和学习率调度。[CIFAR-10 单次开发试验](report_zh.md)已完成。种子 73621 的终点 AP 为 39.10%，平均首学 91.26%，AF 为 54.16 点。相对同种子旧 path 的 AP 提高 2.52 点，仍低于旧 absolute 和旧 free。

## 调用

在项目根目录导入。下面的 `total_loss` 由训练器计算，`steps_per_task` 是实际调用优化器的次数。若使用梯度累加，按更新次数计时。任务长度可变化。

```python
from matrix_trajectory_v228 import MatrixOptimizer

optimizer = MatrixOptimizer(
    model.parameters(), steps_per_task=steps_per_task, lr=0.1
)

for batch in train_loader:
    optimizer.zero_grad(set_to_none=True)
    total_loss = compute_loss(model, batch)
    total_loss.backward()
    optimizer.step()

report = optimizer.finish_task(next_steps=next_task_steps)
```

例中每个任务的迭代器提供该任务全部更新。最后一个任务或下一任务等长时直接调用 `finish_task()`。首任务编号为 0。任务计数不足时拒绝结算，达到给定次数后若未结算则拒绝下一步。任务切换时沿用同一个优化器，并由训练器设置下一任务的学习率日程。调用 `finish_task()` 后，任务内统计清空，保留通过筛选的方向和累计位移。

- 接受单设备、单学习率组的参数迭代器，支持 FP32 和 FP64 主权重与稠密梯度。至少需要一个二维或更高维的参数。按首维与剩余维度展平，短边在前，输出层和其他矩阵同样处理。向量和标量沿用原三次根系数与首任务后的 0.25 倍率。
- 本步有效步长为 $0.0004\sqrt{mn}(\mathrm{lr}/\mathrm{base})/a_0$，$a_0+a_0^3=1$。构造时的 lr 是 base。每步由 `optimizer.param_groups[0]["lr"]` 提供实际学习率。混合精度时先由训练器完成反缩放，使用 FP32 主参数。缺失梯度按零观测处理，零步长不移动权重。
- 优化器只使用参数、合成总梯度、日程、任务边界和自己的状态。数据、损失构造、外接回放和评估由训练器负责。Full 不接受外部长度、样本、标签、特征、logits 或拆开的梯度。
- 断点同时保存模型和 `optimizer.state_dict()`。恢复时使用相同参数顺序、形状、主权重精度、分支和基础学习率，依次恢复模型与优化器。保存内容包括当前任务、步数、探针、各窗统计、历史和累计审计值。优化器保留 FP64 状态，避免 PyTorch 将小矩阵和界值随主参数降精度。数据顺序、其他随机流、外部回放和调度器由原训练器恢复。

## 实现和验收

| 文件 | 作用 |
|---|---|
| [optimizer.py](optimizer.py) | 参数分组、两阶段提交、任务切换、报告、保存和恢复 |
| [history.py](history.py) | 多批 Nyström 估计、双窗最大化较弱能量、尾段检验、低秩历史库 |
| [solver.py](solver.py) | 联合活跃面投影、四次目标、误差上界、进展约束、量化写回复核 |
| [trial.py](trial.py) | 原 v220 / v221 共享头训练器的适配器，兼容 v224 的 driver 工厂 |
| [check.py](check.py) | 数值对照、接口、故障和跨任务测试 |

**方向与预算。** 任务总步数为 $N$，前后各取 $\lfloor N/10\rfloor$ 步用于建基与检验，中间平分两窗。任务少于 10 步不新增记录。使用修正前的单位总梯度建基，用落地位移估计尺度。探针使用独立 CPU 随机流，种子由外层设置、任务与块号在低 32 位区分。第二窗结束固定方向，尾段累计三条对数乘积，以平均乘积达到 20 为检验门槛。检验通过还需三个窗的最低能量超过 $1/(mn)$，且基础半径为正。每块每任务至多新增一条秩不超过二的方向，容量四，历史 Gram 最小特征值至少 0.001。主方法约束净位移，只有 Path 额外维护平方和。

**求解与写回。** 默认进展下限取可行参照的 95%。预计算历史行各独立子集的逆，批量检查至多 81 个历史面组合，通过 Schur 补确定进展行是否生效。每次只重构选中的低秩校正。目标误差门槛为 $10^{-8}+0.005\max(0,-F)$，至多 32 次修正。计算采用 FP64。主参数舍入后用实际位移重新核验界、范数、进展、目标及误差。必要时按原设计向内留出两档余量，再以原始条件检查。若投影落在经过原点的活跃面，且投影残差不超过 $64\epsilon_{64}(a_0+\|y\|_1)$，在构造进展下限前将其视为数值零。真正有正余量的约束不适用此处理。

任一块校验失败会抛出异常，之前准备好的块、向量、历史和任务时钟均不提交。不要捕获异常后擅自把该步计为完成。该保证涵盖优化器的候选校验，外部前向过程中已变化的 BN、训练器状态等不在优化器事务内。

**审计。** `optimizer.last` 只保留最近一次提交的分块标量。常用字段为实际物理长度 length、归一化一阶进展 work、下限 floor、进展乘子 floor_multiplier、误差上界 bound、容许误差 tolerance、修正次数 iterations、历史占用 saturation 和写回内缩 padding。每个任务末的 `report["parts"]` 给出分块均值、峰值及候选登记证据。registered 表示满足插入条件，kept 给出容量筛选后实际保留的任务编号。history_bytes 是低秩因子和标量的有效载荷，cache_bytes 仅统计小型 Gram 和活跃面缓存，两项之和不能代表峰值显存。

## 对照与原训练器

| rule | 目的 |
|---|---|
| Full | 多批估计、双窗选向、尾段检验、可靠性半径和带进展下限的求解 |
| H0L、H1L | 在相同统计窗口下分别使用首批基与新估计，复用 v226 的两条射线与一次可行弦 |
| H0S、H1S | 两种估计都换用误差控制求解，进展系数设为 0 |
| Free、Match | 去掉历史。Match 从第二任务开始仅接收 Full 同种子同一步各矩阵的物理长度 |
| Basis、Min | 多批基加两窗平均，或进一步改为最大化较弱窗能量 |
| NoTest、NoWeight、Once | 从 H1S 分别去掉尾段乘积检验、去掉半径放松、限制为至多一次修正 |
| Path | 从 Full 恢复路径交叉约束，系数为 0.5 |

H0L、H1L、Once 和重标长度后的 Match 只报告精度达标情况，不作为通过误差门槛的主解。各分支均检查实际写回。H0L、H1L 和 H0S 的旧组件依赖项目中的 v226。H0L 与原 absolute 有窗口及数值流程差别，不能直接拿旧分数替代。

[原训练适配器](trial.py) 的 `operator(base)` 可接入原外层训练循环。可选的 directory 用于配对的长度文件。Full 在给定目录时写入，从第二任务起按数据设置、种子与任务号区分，Match 读取。

**[单次试验](protocol_zh.md)**　[队列](queue.csv)仅含 CIFAR-10、73621、Full 一条，共 7100 步。使用[单次配置](cases/pilot/plan.json)与 [start.sh](start.sh)，关闭额外诊断。运行 `python -B analyze.py` 可从[原始结果](cases/pilot/results/run-0.json)和存档复算。原[完整方案](panel_protocol_zh.md)搁置。

**[同一求解器的历史对照](cases/control/report_zh.md)**　同种子 Free 的 AP 为 38.54%。Full 高 0.56 点，旧组终点高 0.95 点，但旧组首学也高 1.075 点。旧组从首学到终点的净下降未减少。[配对判定](cases/control/results/pair.json)与[逐次切换](cases/control/results/switches.csv)列出全部读数。

## 本地核验范围

在本目录运行 `python -B check.py`。本地 Python 3.12、PyTorch 2.6 CPU 与 torchvision 0.21 环境下，15 项检查通过。检查脚本在本地存在 [NumPy 设计参考](../output/research/v228/reference.py) 时额外核对 80 个随机问题的高精度解、同一探针下的方向和尾段分数、FP32 实际写回。缺少该文件时对应三项会明确标记跳过。

还检查了非正交约束、重特征值、进展下限活跃、完全阻断、单次脉冲、无有效基、不同容量的混合批次、六个连续合成任务、多个阶段的断点恢复，以及末块失败时的整体拒绝。两个原训练器用小型 22 矩阵模型测试任务交接和长度传递。另以无预训练权重的 ResNet-18 和合成输入完成一次 22 矩阵块的反传更新。

当前为 PyTorch eager 实现，迭代退出与写回检查会同步设备。CUDA 上的五个任务共 156,200 次矩阵更新均通过[写回复核](cases/pilot/results/audit.csv)。尚未验证 CUDA Graph。
