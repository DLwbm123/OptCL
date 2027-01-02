# miniImageNet 的单遍无边界小试

## 研究问题

用同一份 100 类图像比较两种分布变化。主问题是逐段增加噪声时，冻结的 ResponseAdam 相对连续 Adam 能否提高最终平均准确率，同时保持末段的学习。次要问题是同样的更新进入类别互斥流后，输出是否集中到最近五类。SPIN-AdamW 作为同样不接收切换通知的外部参照。预先保留全部六条结果。小试只用一颗新种子，不能用来推断跨种子稳定性，也不替换 Office-Home 的复验。

## 数据和训练流

沿用 [Mai 等，第 7 节和附录 B](https://arxiv.org/pdf/2101.10423#page=9)及其[读取程序](https://github.com/RaptorMai/online-continual-learning/blob/6175ca034e56435acd82b8f17ff59f920f0bc45e/continuum/dataset_scripts/mini_imagenet.py)的划分原则。使用[作者项目](https://github.com/RaptorMai/online-continual-learning/tree/6175ca034e56435acd82b8f17ff59f920f0bc45e)所指的 [Kaggle miniImageNet](https://www.kaggle.com/datasets/whitemoon/miniimagenet) 第 1 版。合并三个分区的 64、16、20 个类，校验各类互斥、每类 600 张、84×84 RGB、类别索引与数组对应。种子 781219，通过 NumPy RandomState 逐类打乱，每类前 100 张测试，其余 500 张训练。训练和测试索引无交集，两条流共用划分。

|流|固定设置|评估|
|---|---|---|
|Noise|训练和测试池分别全局打乱，切成 10 个等长段。归一化到 [0,1] 后加入独立高斯噪声，标准差从 0 到 0.36，步长 0.04，截断到 [0,1]。训练与测试噪声分别使用相同的 CUDA 随机数种子 781229 和 781230，各优化器间配对|每 500 步评测已见段，每段 1,000 张，测试扰动全程固定|
|Split|100 类打乱后分成 20 个互斥组，每组 5 类，组内打乱，单头 100 类，始终不屏蔽未见类|每 250 步评测已见组，每组 500 张|

Noise 参考作者的[强度](https://github.com/RaptorMai/online-continual-learning/blob/6175ca034e56435acd82b8f17ff59f920f0bc45e/config/data/mini_imagenet/mini_imagenet_noise.yml)及[扰动实现](https://github.com/RaptorMai/online-continual-learning/blob/6175ca034e56435acd82b8f17ff59f920f0bc45e/continuum/non_stationary.py)，段内强度不变。这是分级噪声实验。Split 的分组也见 [RAR 补充材料表 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/b6ffbbacbe2e56f2ec9a0da907382b4a-Supplemental-Conference.pdf#page=5)。这里使用自行生成的固定索引，训练优化器及参数也不同于上述论文，只对本训练器的配对结果作差。

## 固定更新

- 按[网络定义](https://github.com/RaptorMai/online-continual-learning/blob/6175ca034e56435acd82b8f17ff59f920f0bc45e/models/resnet.py)和[读出维度](https://github.com/RaptorMai/online-continual-learning/blob/6175ca034e56435acd82b8f17ff59f920f0bc45e/utils/setup_elements.py)搭建 Reduced ResNet-18，宽度 20、40、80、160，640 维特征接 100 类头。所有模型均随机初始化，无预训练。标准 BN 全程每步更新，评估时只读。每张训练图像只出现一次，批量 10，5,000 步，交叉熵，一次总梯度反传，无回放、剪裁、调度、额外增强或模型平均。优化器不接收切换提示或任务编号，模型和训练器不按切换修改状态。
- 三组均使用 FP32，学习率固定为 0.001，β₁=0.9、β₂=0.999、ε=1e-8，无权重衰减。连续 Adam 和[冻结 ResponseAdam](../matrix_balanced_v375/response_adam.py)保持同一实例。后者草图种子为 0，增益 0.05395185521001596，秩上限 32，沿用 10/20/5 周期与一窗延迟。按[式 7–9](https://arxiv.org/pdf/2610.27835v1#page=4)的 [SPIN-AdamW](../matrix_reference_v383/sequence.py) 取 α=β=0.05，在其慢参数上评估，第一次运行前用 CUDA 逐步核对快慢序列。
- [6 条顺序](plan.json)共 30,000 步。初始化、训练顺序和输入噪声按流配对，核对首批损失、梯度范数、优化步数、头部参数更新、方向正交误差和每个整数命中数。不进行测试集搜索。

## 预设读数

- 主读数为 Noise 上 ResponseAdam 减连续 Adam 的终点各段等权均值（AP）。另报与 SPIN 的差值、Split 的两组差值和所有单组读数。准确率差用百分点。首学取各段刚学完时的等权平均。旧段取末段之前的全部段。旧段净降取刚学完减终点，AF 取终点之前各阶段末的最好读数减终点，均在旧段平均。另报末段、首段终点、各阶段已见段均值曲线。
- 只有旧段终点提高且净降减少才记为保持改善的方向信号。平均首学或末段下降超过 1 点单列为学习代价。首学近随机时，零遗忘不能解释为有效保持。Split 对旧 9,500 张另计预测为最后五类的比例。训练梯度计算点的命中率只作诊断，SPIN 此处用插值点。
- 计时从第一批前到末次评估完成，包括训练和阶段评估，不含准备数据与模型。显存峰值包含输入缓存，另记优化器张量存储，SPIN 包含快慢参数副本。共享单卡的一次耗时只用于估算成本。

## 执行与停止

Office-Home 五组结束后在原 GPU 4 串行插入本小试，结束再继续已登记的在线码本消融。首次启动计入下载、处理、训练和任意重试，合计不超过 2 小时。新增占用从 0 起算，原始归档 1,073,666,401 字节，转换数组约 1.27 GB，预估合计低于 4 GB，6 GB 为硬性目录保护。每条启动前可用显存须超过 8 GiB，分配器限制 10%。下载中断可续传，解码只解析数组并核验结构，不反序列化执行外部对象。数据不上传。

沿用前序软件环境，在本目录 device 写入 4，在 start.epoch 写入首次启动 Unix 秒数，执行 bash start.sh。运行失败保留记录，修复不覆盖完成的轨迹，不重置时钟。完整后在本目录用 Python 运行 analyze.py 从整数计数复算。超时、不配对或非有限数值按未完成报告，不用部分数据代替全表。
