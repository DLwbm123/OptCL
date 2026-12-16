# 视觉持续学习三组同协议比较

目标是更换优化器，复用作者的训练与评价代码。外部主对照为 FOGO。项目候选来自此前冻结的 [v169 开发规则](../transfer_matrix_v169/path_zh.md)和[选择程序](../transfer_matrix_v169/choose.py)，只用先前两条开发流确定，三组统一使用同一编号。允许先运行外部对照，锁定候选前不取出本轮分数。首批每种基准一对，随后补齐剩余预定配对，即使第一对表现不好也按原方案报告。不根据本轮评估改变优化器。

## 来源与执行顺序

以 [FOGO 作者仓库的固定修订](https://github.com/CruiseResearchGroup/FOGO/tree/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning)和 [论文 v2 附录 E.2](https://arxiv.org/html/2606.10406v2#A5.SS2) 为依据。数据、上游源代码和权重留在训练环境。每条轨迹由独立进程调用相应目录的 `train.main`。两方共享模型、数据划分、轮数、验证日程、裁剪、损失和 CL 方法。记录任务终点、各任务训练步数、时间、训练阶段显存峰值与记忆交接量。只按相同条件配对，不混合协议。未复制主表其他优化器的结果作为本地测量。

| 基准 | 训练与评估 | 配对 |
|---|---|---:|
| [PACS Domain-IL](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/domain_il_pacs/scripts/run_pacs.sh) | ImageNet 预训练 ResNet-18，固定七分类头，224 像素。四域各 15 轮，batch 32。无附加方法、ER、EWC、DER++ | 每种 3 个顺序 × 种子 0、1 |
| [CIFAR-10 Class-IL](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/class_il_cifar10/scripts/run_class_il.sh) | 从头训练 ResNet-18，固定十分类输出，顺序 01、23、45、67、89。每组 20 轮，batch 128，DER++ | 种子 1 至 5 |
| [CIFAR-100 Task-IL](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/task_il_cifar100/scripts/run_fogo.sh) | 从头训练五层 AlexNet，每任务十类，提供任务编号，不回放。batch 64，最多 200 轮，5% 验证集，连续 6 轮无改善减半，按验证损失恢复 | 种子 0 至 3 |

[运行清单](plan.json)中每行依次为基准编号、CL 方法编号、域序、种子、优化器。基准按上表从 0 起编号。CL 方法 0、1、2、3 对应无附加方法、ER、EWC、DER++。优化器 0 为 FOGO，1 为项目候选。行号从 0 开始，总共 33 对、66 条完整轨迹。每对同设备。配对控制初始化种子和数据划分，优化器内部的随机数消耗可使后续随机流分叉。PACS 每次使用三种域序和两种种子的全交叉，六条不作为独立同分布样本。报告轨迹均值与样本标准差、逐对差值与获胜数。主指标为最终任务平均准确率，结合原实现遗忘、旧任务终点、首学与末任务解读。

## 论文与代码的区别

1. PACS 用现有 flwrlabs/pacs 的 9,991 张图，按原图类名和文件名匹配 ImageFolder 排序，按作者代码逐域逐类用训练种子做 80/20 划分。复用 PIL 双线性 224 缓存并保留变换。作者循环从第二域起把 BN 置于评估模式。ER、EWC、DER++ 参数及 FOGO 的顺序与方法相关配置沿用发布脚本。[数据映射](prepare.py)检查唯一文件名，每个域与类别各抽一张核对缩放。原论文逐图名单不可得。PACS 曾用于开发，本轮重新划分与以往开发图像可能有交集。
2. CIFAR-10 的论文附录 E.2.2 写回放 batch 32，两个损失权重 0.1、0.5。[作者复现说明](https://github.com/CruiseResearchGroup/FOGO/tree/59a769f53c781c7ce5351551b1a4e948f6ca1619#53-class-incremental-learning-on-cifar-10)与[程序配置](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/class_il_cifar10/config.py)为 batch 16，权重 0.25、0.25，温度 2。本轮双方采用后者，容量 200。
3. CIFAR-100 用作者提供的二阶长期记忆 FOGO。发布版解析了 `--no-aug True`，但[数据类](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/task_il_cifar100/task.py)仍构造随机裁剪和翻转。[适配](protocol.py)在两个优化器中都把训练变换设为同一确定性归一化，落实论文和命令行要求。论文主口径为任务内掩码准确率，取 `til_acc_on_t`。上游另外打印的全部类别准确率单列，绝不代替前者。Task-IL 遗忘用旧九组在各任务末的掩码峰值减最终值，明确标为本项目补充。

## 优化器与证据边界

- FOGO 使用上游工厂原有各参数组、学习率、历史交接和任务顺序配置。三个脚本的基础学习率分别是 0.00005、0.002、0.001。项目方法在三组统一沿用开发前锁定的原生步长 0.1，继承脚本相对预热与衰减比例。不同更新的尺度定义不同。没有在正式分数上搜索学习率或调整步长。
- [矩阵适配](bridge.py)只把任务私有的可训练行作为新增参数。两个共享头实验没有新增块。退出时仅对当前任务训练样本做六批估计，不使用旧任务图像作额外测量。标准 ER 和 DER++ 中两方都使用对应的回放损失。Task-IL 恢复最佳验证权重时，项目方法同步恢复该时点的响应坐标和统计量。每次交接按实际写回检查误差。
- 上游评测曲线和最终统计保留在本地，不联网记录。PACS 的原生遗忘按旧三个域，CIFAR-10 沿用包含最后一组的五组口径，记录训练循环实际维护的峰值。附加的统一指标按任务终点算旧组遗忘，不直接和原生口径混用。计时受同卡并发影响。方法存储只统计交接张量，CL 模块、模型、激活和临时工作区分开理解。
- 独立实验共用[时间与存储上限](limits.json)，包含准备、检查和重试共 22.5 小时。新目录 5 GB 停止，盘上保留至少 50 GB 可用。无训练权重落盘。错误只允许在保持科学配置的前提下修复后重开缺失轨迹。超过时限或存储线即停并披露缺失对。全部预定配对结束后汇总，不用它们继续筛选。
