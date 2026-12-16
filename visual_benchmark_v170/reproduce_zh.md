# 配对复算与训练环境

## 不加载模型的复算

将仓库的目录关系保留，使用 Python 3.11 以上版本，在此目录运行

```bash
python3 -B lock_rule.py
python3 -B analyze.py
python3 -B retention.py
python3 -B curves.py
python3 -B response.py
python3 -B sensitivity.py
python3 -B table.py
python3 -B pacs_table.py
python3 -B cifar10_followup.py
python3 -B cohorts.py
```

[候选锁定](lock_rule.py)使用前置开发集的选择记录，正式评估脚本不会读取候选以外的开发成绩。训练尚未全部结束时 `python3 -B analyze.py --partial` 仅处理已配齐的记录。最后的完整复算要求主清单 33 对及补充 5 对全部到齐。

- `results/run-I.json` 对应[主清单](plan.json)的零基行号，补充清单从 66 开始。每个偶数行及其后的一条奇数行是一对。脚本核对训练和测试数量、架构对应的任务序列、设备、冻结配置、训练步数、验证恢复位置以及正确数一致性。
- [CIFAR 逐组图](results/cifar.svg)与[源表](results/cifar.csv)按相同训练种子聚合每个已见组在各阶段的测试正确率，重建协议单列。右侧差值先配对再求均值，单位为百分点。
- `streams.csv` 是逐次测量，`tasks.csv` 是每个阶段各已见任务的正确数，`summary.csv` 为各条件的原始均值和样本标准差，`paired.csv` 为每对差值，`contrasts.csv` 为对应平均差和获胜次数。差值均为项目候选减 FOGO。`ap` 和 `af` 的方向分别是越高越好和越低越好。`old` 是不含末任务的旧任务终点均值，`learn` 是每个任务刚学完时的均值，`last` 是末任务成绩。`end_af` 统一按旧任务在各阶段结束时的最大值减最终值，分母为任务数减一。Task-IL 的 `all_ap` 是未提供任务编号的补充输出，不能作为对应论文主指标。
- 时间为作者训练循环的分阶段计时，加上交接。包含循环内的评估，独立任务末评估不在该项内。每个进程独立计时，GPU 并发程度不同。`state_mb` 以实际交给下一任务的最大张量字节数除以一百万，FOGO 统计导出的记忆对象，项目候选统计低秩状态。模型、本任务的梯度与动量、公共回放和正则模块不在此项内。`peak_mib` 以进程训练阶段已分配显存峰值除以 1,048,576。
- `retention.py` 从整数正确数复算。分别固定旧任务与最早一半任务，取各自刚学完、再学一个任务、全部学完的正确率。`retention-contrasts.csv` 中终点差等于同组首学差、首次切换时变化的差、后续变化的差三项之和。另列 PACS 的顺序和种子边际。用于解释保持能力，不用于筛选候选。
- `check-*.json` 来自合成输入，验证训练框架的前反向、状态交接、私有行、验证恢复和 CL 模块可运行。这些数值没有参与方法选择或计分。

[配对差的补充分析](sensitivity.py)在首批结果后加入，不参与预设选择。逐对核对早期变化和终点的算术关系。PACS 每次整组去掉一个域序或一个训练种子，CIFAR 每次去掉一个种子。保留其余配对的均值范围，用于查看结论是否被一个顺序或种子左右。这个范围不能用作置信区间。`sensitivity.csv` 还给出每对差的范围和样本标准差。`omissions.csv` 中记录每种删除方式的均值。

[保持曲线](results/early.svg)和[源表](results/early.csv)固定观察任务序列的前半部分。PACS 和 CIFAR-10 取前两组，CIFAR-100 取前五组。每个点都先在这一组任务中等权平均，然后跨配对取均值。终点和 `early` 子集独立复核。上排与下排的纵轴刻度不同，不能用线段的斜率直接比较数据集。

[逐组贡献](cifar10_followup.py)要求 CIFAR-10 五对完整结果，并模拟有无额外边界抽样时的组号组成。脚本不读取模型或图像。解读见[PACS 和 CIFAR-10 汇总](pacs_cifar10_zh.md)。

## 路径修正与下一任务的保持

在首批配对后补充[响应检查](response.py)，仅作诊断。它从每条轨迹中重新计算第 $t-1$ 组在训练完第 $t$ 组后相对首学的准确率变化。对 $t=2,\ldots,T$ 等权平均，再取候选减去 FOGO，得到 `change_gap`。正值表示过渡后相对保留更多。这和[固定旧组分析](retention.py)的 `first_change` 独立核对。所有过渡都参与，最后一组没有下一个任务，不能作为待保持组。

[分阶段记录](results/response-phases.csv)还给出候选的[路径修正](../transfer_matrix_v169/path_zh.md)在热身之后实际执行的统计。按矩阵与步计数，`left` 和 `right` 是对应侧正部触发的频率，先对各旧组平均。这里仅指新增路径项，两侧另有基础更新。`touched` 为修正范数超过原步范数万分之一的比例，`capped` 为触及半径上限的比例。`rms` 是各次修正平方范数总和与提议平方范数总和之比的平方根。`reduction` 是对同一状态下的原提议和修正提议分别计算路径罚项后，总罚项的相对下降。以上均以百分数记录。`work_error_ppb` 是修正前后总一阶下降量的相对差乘以十亿，不能代表逐步误差上界。

[条件均值](results/response.csv)先在每条轨迹内部加总，再对各轨迹的比率等权平均，一阶差异只报各轨迹最大值。任务增量统计包含验证回退之前实际执行的全部步，准确率取恢复后模型。局部代理量的下降不等价于分类正确率的提高。没有独立开关该项的正式测试对照，不能仅凭这些观测归因。

## PACS 记忆表

[分组表](pacs_table.py)把各方法传到下一任务的最大张量存储与共享的持续学习模块相加，统一用 MiB。与跨数据集表中只列优化器状态且使用十进制 MB 的列分开。没有将训练中峰值显存代入这一列。

- 共同开销从[作者实现](https://github.com/CruiseResearchGroup/FOGO/tree/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/domain_il_pacs/interventions/cl_methods)的张量形状推算。在线 EWC 保存一份参数快照与一份对角 Fisher，均为 FP32。七分类 ResNet-18 共 11,180,103 个参数，合计约 85.30 MiB。ER 保存 100 个 FP32 三通道 224 × 224 输入和 int64 标签。DER++ 再存每个样本七个 FP32 分数。两者均约 57.4 MiB。未计 Python 对象开销。
- 优化器项按运行中交接的对象统计，排除末次无需传给后续任务的状态。FOGO 的上游交接还包含投影、快照等张量。超过一个视图共用一块底层存储时仅计一次。项目项含低秩基、累计响应和路径能量。[论文 v2 表 4](https://arxiv.org/html/2606.10406v2#A6.SS2)将优化器记忆列为质心。这里的统计范围更宽。整表没有直接填入论文数值。

## 运行输入

[上游修订](https://github.com/CruiseResearchGroup/FOGO/tree/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning)中三个实验子目录的 Python 文件置于 `source/`。保留 `models`、`interventions` 及其相对层级。未在本仓库重新发布第三方源码、权重或数据。[参数](protocol.py)保留原配置解析器、优化器工厂及任务对象，[入口](trial.py)调用相应原版 `train.main`。W&B 与进度条只使用本地接口，不创建在线运行。核查配置时请同时阅读[三组协议](protocol_zh.md)和[表 6 补充说明](supplement_zh.md)。

- 训练环境沿用 [v169](../transfer_matrix_v169/reproduce_zh.md)，另需 torchvision、einops、requests、tqdm。使用 FP32 训练。`data/cifar-10-batches-py` 和 `data/cifar-100-python` 为 torchvision 原始 Python 版本的训练和官方测试文件。确定性图像变换缓存于进程内存，随机裁剪或翻转仍由相应代码逐次生成。
- PACS 复用 [v16](../pacs_gate_v16/prepare.py)的原始数据表与 224 像素缓存，分别映射为 `data/rows.parquet` 和 `data/pixels.npy`。使用带 PyArrow、Pillow、NumPy 的环境运行 `prepare.py`，按文件名恢复行号。真正的 80/20 划分由作者的 PACS 数据类执行，未复用 v16 的分区名单。预训练权重位置见 [start.sh](start.sh)。
- [桥接](bridge.py)对所有共享矩阵按形状分组。任务增量设置中，只有实际激活的十行参与当前任务的私有矩阵更新。切换任务前仅从本任务训练划分抽取六批，每批 128，微批 8。退出统计恢复随机数流。学习率变化时重新捕获矩阵更新计算图。验证恢复同步回退实际写回对应的记忆坐标。上游 FOGO 仍使用原代码的恢复流程。

## 调度

在单独运行副本内准备空结果目录。原运行使用绝对截止时间，另行复现需要在启动前按可用资源明确新的设备、路径和时间窗。原记录停止时刻不得为重试修改。[保护进程](guard.py)每条轨迹启动一个独立解释器，完整写入后原子改名，重启跳过已完成记录。环境中的 `SLOT` 是数字工作槽，`DEVICE` 来自清单，`ROWS` 为同设备的逗号分隔行号，`JOB` 区分检查和正式训练。在同一工作槽内，配置指定的有限行按顺序运行。以下各为一个示例

```bash
SLOT=80 DEVICE=5 JOB=check ROWS=0,3 bash start.sh
SLOT=10 DEVICE=5 JOB=run ROWS=0 bash start.sh
```

正式训练前须完成对应清单中全部合成检查。项目候选的正式训练还需锁定 `selection.json`。原环境挂载检查、内核缓存、剩余容量和时限设置位于入口与保护进程中。
