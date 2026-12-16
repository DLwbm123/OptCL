# 哪些设置相同，哪些属于优化器自身

公共训练以[固定版本的作者代码](https://github.com/CruiseResearchGroup/FOGO/tree/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning)为准。双方用同一种子构造模型和任务，调用同一训练循环，使用相同训练、划分、损失与评估逻辑。比较的是两种完整的优化器，边界统计方法、原生步长和状态不同。正式结果没有用于挑选版本。

## 两种类别增量

- [CIFAR-10](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/class_il_cifar10/train.py#L384-L417)和[百类补充](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/task_il_cifar100/train.py#L446-L499)共用各自的全类别输出和 DER++ 损失。每步都执行当前数据的监督学习与相同配置的回放，使用相同逻辑更新缓冲区。该结果不代表无旧样本学习。与开发流中仅对本组求交叉熵、冻结旧行、无回放的结果不可直接相减。
- 在[十类](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/class_il_cifar10/train.py#L537-L554)及[百类](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/task_il_cifar100/train.py#L655-L672)有回放的情形下，上游从第二任务末起，在记录本次终点评价后切到训练模式，再利用回放缓冲区做一次梯度统计，并在相应实现支持时用于方向打分。没有额外的参数步，但可能更新 BN 的运行统计或推进随机流。保留这一官方行为。
- 项目方法从当前任务训练划分取六个批次，每批 128，模型置于评估模式，分成大小 8 的微批，估计左侧低秩响应。右侧的方向统计在训练中累计。实现见[退出流程](../transfer_matrix_v169/streams.py)和[适配器](bridge.py)。额外统计不读取旧任务样本。已见类输出均参与训练，没有新增行参与分配。该差异不能从正式结果直接分离出来。

## 域增量与任务增量

- [PACS](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/domain_il_pacs/train.py#L308-L320)的 FOGO 会依据顺序和持续学习模块使用上游预设。项目方法在所有顺序、方法和数据集上共用同一个编号与基础步长。官方模型与数据读取逻辑在[协议](protocol_zh.md)中说明。
- [CIFAR-100 Task-IL](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/task_il_cifar100/train.py)使用当前类别掩码。从第二任务起执行上游关于一维参数梯度清零的规定。每个任务单独依赖本任务验证损失减小步长并恢复最佳权重，两方达到早停的轮次可能不同。该组均无回放，评估提供任务编号。
- 同一个图像样本在随机训练中不承诺每步完全相同。随机采样和状态演化可以在训练途中分开。脚本核验同一对的设备、顺序、训练种子、任务规模和计步。一致的是设计与配置，不对随机流完全一致、优化器计算量相等或原论文成绩复现作额外保证。

## 分数核对

1. 百类共享头的[首条 FOGO](results/run-66.json)在 10 × 50 轮后 AP 为 9.74%，与[论文 v2 表 6](https://arxiv.org/html/2606.10406v2#A6.SS2)的五次均值 20.94% 相差较大。已核对 100 个类别的覆盖，十个阶段各训练 5,000 张、测试 1,000 张，完整 20,000 步。使用全类别损失、500 的缓冲区和无随机增强的变换。原厂配置提供相应模型分支，[代码清单](https://github.com/CruiseResearchGroup/FOGO/tree/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning)没有单独的表 6 启动脚本。学习率细节、种子与原文实验能否逐项对齐未知。这项应标作协议重建。
2. `cl/avg_acc` 来自记录各任务终点时计算的分任务均值。另一个 `final/acc_full` 来自最后一次边界处理后对合并数据的单独前向。百类共享头首对中，FOGO 的两项分别为 9.74%、9.96%，项目为 4.69%、4.68%。这点读出差异解释不了与论文数值的距离。保持预定 AP 口径，无需在两次读出间挑选。
3. 对 [AlexNet 任务增量](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/task_il_cifar100/models/__init__.py#L211)，作者关闭 BN 运行统计。按任务分批测试与合并测试不保证等价。主指标始终为按已知组掩码得到的十个任务准确率的均值，训练循环的全类别遗忘也不能与它配成一组。
4. 对 CIFAR-10 核对了作者的[启动脚本](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/class_il_cifar10/scripts/run_class_il.sh)和[汇总程序](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/class_il_cifar10/summarize.py)。前者声明对应图 3 及表 10，后者取末次 `avg_acc`、`forgetting`。本轮保留日志打印前的小数精度。论文 v2 [表 10](https://arxiv.org/html/2606.10406v2#A7.SS1)的完整 FOGO 为 46.35% AP、48.27 点 AF。作者公开配置与论文附录的回放参数有差异，见[主协议](protocol_zh.md)。不将两者视为相同测量，不用论文分数替换同机配对。
5. CIFAR-100 两种设置中的浮点异常、验证恢复、失败重试与各阶段核对值见[数值记录](numerics_zh.md)。对照、PACS 和 CIFAR-10 均未启用额外的精度修复。
