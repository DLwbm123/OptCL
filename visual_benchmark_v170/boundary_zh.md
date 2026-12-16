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
