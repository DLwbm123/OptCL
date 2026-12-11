# CIFAR-100 每任务十类：与 PyCIL finetune 对齐

本轮运行前锁定。后续本项目 CIFAR-100 类增量默认使用这里的分类头、训练交叉熵和评估规则。复核的 PyCIL 提交为 f3509b8ca3f20660ce4aa13f19d5283de81b4b35。各任务只提供新增十类训练数据，按到达顺序将原标签映射到连续索引。分类头从 10 行起，每个任务扩展 10 行、复制旧权重与偏置。新线性行使用 linear Kaiming uniform，bias=0。训练只将新增十列送入交叉熵，标签减去已知类数；评估 Top-1 使用全部已见类，不给任务 ID。另报给定任务的 10 选 1 和跨任务错误率。

与 v22 固定相同类别排列、开发划分和种子 316100。从第一任务重新训练。前两个任务分别按正、反序，从同一新协议前缀及相同新增行出发，对比 Adam、硬投影、秩32/20%谱预算。第二阶段不回放旧样本，投影分支在边界上一次统计旧 train。优化器按任务重建且无权重衰减，旧分类器行在切片 CE 下梯度为零，单独验证旧行不变；新增行无历史约束，投影作用于有历史的骨干。T1→T2 的 Adam 继续到 T10。保留切换前10类、刚扩头但未训练时20类、第二阶段逐轮20类，以及全序列准确率矩阵。

本项目使用 ImageNet ResNet-18、96×96、15 epochs/任务、Adam 2.5e-5、batch 128、固定 BN 运行统计、BF16 前向、裁剪 1。保留这些设置以比较优化器；不复刻 PyCIL 的 SGD、训练日程、增强或官方测试集成绩。单一模型种子和类别排列。相对 Adam 的开发筛查沿用旧任务均值提升 ≥2 pp、两顺序为正、新任务最终和逐轮平均分别 ≥−1 pp。正式 test 封存。与 v22 差值反映分类头和训练协议的联合变化。

复现时本目录与 v16/v17/v19/v20/v21 并列，data 指向 CIFAR-100 原目录，复用 v17 的 start.sh。在 pro5000 GPU 5、项目原 data 盘执行，小型 JSON 入库，预估新存储 <150 MB，2 GB 写入上限，小于 24 小时硬超时。建库和权重原地使用。

[PyCIL 损失](https://github.com/LAMDA-CL/PyCIL/blob/f3509b8ca3f20660ce4aa13f19d5283de81b4b35/models/finetune.py#L146-L155) · [分类头扩展](https://github.com/LAMDA-CL/PyCIL/blob/f3509b8ca3f20660ce4aa13f19d5283de81b4b35/utils/inc_net.py) · [分类头初始化](https://github.com/LAMDA-CL/PyCIL/blob/f3509b8ca3f20660ce4aa13f19d5283de81b4b35/convs/linears.py)
