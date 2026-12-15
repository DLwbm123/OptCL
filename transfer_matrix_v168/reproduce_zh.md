# v168　复算与运行

## 复算

只需标准库 Python 3.11 或更高版本，无需训练环境。在本目录依次运行

```bash
python3 -B analyze.py
python3 -B diagnose.py
python3 -B axes.py
python3 -B contrast.py
python3 -B plot.py
```

[主分析](analyze.py)需要每个阶段有且仅有配置指定的聚合记录。传入数字可只处理指定阶段，例如 `python3 -B analyze.py 0`。检查每条记录的配置、步数、任务类序与种子、冻结行、混淆矩阵、数值界、记忆交接和 T1 一致性后再汇总。[因子与分层分析](diagnose.py)、[矩阵分类汇总](axes.py)、[成对差值](contrast.py)和[绘图](plot.py)读取复算结果。先均分同一配置内的轨迹，差值则按相同架构、类序与种子逐条作差再平均。没有把跨阶段用过的图像视为新样本。

- `phaseN.json` 给出待执行的任务。结果文件名为 `run-N-M-P-A.json`。N 为阶段，从 0 开始。M 为模型编号，0 代表 ResNet-18，1 代表 DeiT-Tiny。P 是该阶段配置内的配对位置。A 为方法编号，含义见相应方案。所有 `results` 中的 JSON 都是汇总统计，没有样本、模型权重和逐图输出。
- `streams-N.csv` 和 `summary-N.csv` 分别是逐条与汇总读数，`cells-N.csv` 是每一阶段对每个任务的评测。`acc` 表示训练结束后的百类准确率，`old` 和 `early` 分别为旧九组、前五组终点，`first` 为第一组终点，`within` 为旧九组各自在原十类内的准确率。`af` 为旧九组从历史峰值到终点的下降。`plastic` 与 `last` 为十次首次学完均值和末组准确率。`aaa` 为每一阶段所有已见类准确率的均值。`lag` 限于前五个任务，以保持经历同等后续任务数时的比较口径一致。
- `first_drop` 与 `later_drop` 分别是初学到下一阶段、下一阶段到终点的下降。每段拆为 `local` 与 `cross` 两项，额外的 `peak_bias` 记录峰值与初学的差。`competition` 是终点旧组的组内准确率减联合准确率。`to_last` 的分母则是全部旧样本，包含本来就在组内认错的图像。准确率按百分比、变化和遗忘按百分点。
- `paired-N.csv` 与 `effects-N.csv` 对照预先选择的参照。`deltas-N.csv` 是同阶段所有完整同流组合的双向差。`restore` 给出恢复不同参数的同一评估副本干预。`feature` 中 DeiT 编号 0 为图像投影的空间均值，1 至 12 为逐块的类别标记，13 为最终归一化后的类别标记。ResNet 依次取最大池化、四段残差块和平均池化。
- `layers` 和 `coverage` 按各矩阵与参数组报告平方范数及能量比。`relative` 为相对位移比例，乘一百为百分比。其余覆盖率已是百分数。`steps` 是实际写回路径累计，`positive` 指右侧 T1 偏移增加的矩阵步占比。`state` 与 `peak` 用 MiB，前者只算交给下一任务的张量，后者是训练与边界阶段的进程已分配显存峰值，包含同进程留在内存中的评估参考。`minutes` 为训练和边界之和，`seconds` 为包含评估的实际序列时长。

## 从头训练

复用[上轮环境](../transfer_matrix_v167i/reproduce_zh.md)的预训练权重、依赖和确定性设置。保留仓库相对目录。为新的运行单独准备空结果目录，将 CIFAR-100 Python 训练文件只读链接到 `data/train`，DeiT 权重链接到 `resources/weights.safetensors`。无需官方测试文件。ResNet 权重与上游工厂由 `BASE` 定位。训练入口中的机器挂载和环境为原实验设置，复现到其他机器时需适配环境路径。请在副本内运行，避免覆盖已完成的记录。

[部署脚本](start.sh)设置离线缓存、显存余量和确定性配置。[监护脚本](guard.py)与各进程共用初始 Unix 秒 `start_epoch` 和绝对停止 Unix 秒 `stop_epoch`，首次运行写入，重试不重置。每轮先作无图像代数检查，退出码为零后按 `phaseN.json` 的 `slots` 用相应设备与不同数字槽位运行。下面给出 A 的检查和一个工作进程的例子。

```bash
DEVICE=6 SLOT=100 ROUND=0 JOB=check bash start.sh
DEVICE=6 SLOT=10 ROUND=0 JOB=train bash start.sh
```

每个工作进程按配对顺序读配置。完整文件用原子改名写入，重启时跳过已完成项。失败后须先诊断，不能改动种子、重新选类序、改变阈值或复用部分训练轨迹。要在原始墙钟预算内完成全部工作，需按资源并行执行其余槽位。以上命令仅为部署示例。

## 附加保持分析

`python3 -B cohort.py` 从每条原始记录构建 [固定任务组分析](cohort.py)。`cohort-N.csv` 与 `cohort-means-N.csv` 按 T1–5、T6–9、T1–9 取均值，`near` 表示学完到下一阶段，`far` 表示再往后至终点。`latest_loss_min` 和 `latest_loss_max` 是终点组内正确且联合预测在最新组的重合比例的上下界，分母为相应任务组的全部样本。程序没有使用任何逐图输出。

在所有阶段完成后，按下列顺序补充运行

```bash
python3 -B bounds.py
python3 -B screen.py
python3 -B decision.py
python3 -B retention.py
```

[界的复算](bounds.py)使用有左侧测量的阶段和各组留存表。[候选选择](screen.py)只使用 A、C、D、E 两条开发流的配对差。若存在新复核配置，检查候选编号、归因对照和方法设定是否对应。[判定](decision.py)分别给出各架构相对三个参照的结果和各类序、各训练种子的边际均值。新复核仅在配置带有 `confirmation` 标记时执行。[终点图](retention.py)还将候选的百类变化分解为前五组、接下来四组与最后一组的贡献，分别按 0.5、0.4、0.1 加权。三项逐对相加为百类变化。`delta_within` 与 `less_competition` 相加为旧九组变化。峰值变化减去旧九组变化为平均遗忘变化。

## 补充的机制检查

`python3 -B interaction.py` 根据 A、E 已有配对分解[两种预算分配的交互](allocation_zh.md)。这是事后分析，不改变入选规则。

[正交坐标、无新增块与反例](symmetry.py)需要训练环境的 PyTorch 依赖和相同的模块路径。设置好 `BASE`，在本目录的 CPU 环境运行以下命令，即可复算[合成输出](results/geometry.json)。[有限步长修正](finite_step_zh.md)只在合成矩阵上检查，没有加入任何训练。单独运行 `python3 -B finite_step.py` 时只需 PyTorch。

```bash
python3 -B - <<'PY'
import json
import symmetry as s
import finite_step as z
print(json.dumps(dict(training=False,device="cpu",symmetry=s.checks(),
    counterexample=s.counterexample(),finite=z.checks(),example=z.example()),indent=2))
PY
```

`python3 -B competition.py` 从每条复核记录的十个对角点、末组、前五组和旧九组复算组内正确率、竞争损失以及联合正确率。`competition-pairs-5.csv` 是相同模型、类序和训练种子的逐对变化。`lost` 为正值时，候选比参照多损失了相应百分点。`components-5.csv` 中的 `less_competition` 采用相反符号以便直接相加。
