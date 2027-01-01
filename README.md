# OptCL · 持续学习优化器

## 已冻结的 ResponseAdam

[方法与实验汇总](matrix_evidence/boundary_free_zh.md) · [单文件 PyTorch 实现](matrix_balanced_v375/response_adam.py) · [冻结记录](matrix_evidence/response_adam_freeze_zh.md) · [FOGO 对齐实验计划](matrix_evidence/evaluation_plan_zh.md) · [恢复与计时](matrix_portable_v376/report_zh.md)

**ResponseAdam** 从总梯度估计输入侧方向，记住矩阵参数在这些方向上的历史响应，周期性修正 Adam 的提议。优化器不接收任务编号或切换通知，不保存样本和激活。训练器仍按域安排数据，并在第一域之后固定 BN 统计。

预训练 ResNet-18，四个域共享一个可训练分类头，无回放。每行采用三种域序、两颗种子，每域 15 轮。列出四域终点平均准确率 AP（%）及舍入前计算的配对差（百分点）。

| 数据 | Adam 逐域重置 | Adam 连续 | FOGO | ResponseAdam | 相对连续 Adam | 相对 FOGO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [PACS 224](matrix_alignment_v379/report_zh.md) | 82.10 | 82.79 | 87.68 | 90.55 | +7.75 | +2.86 |
| [Office-Home 224](matrix_independent_v380/report_zh.md) | 66.97 | 68.20 | 74.48 | 73.47 | +5.27 | −1.01 |

PACS 参与过开发，Office-Home 为冻结后新增。相对连续 Adam，两组各六对都提高，主要来自旧域少掉分。对使用真实切换信息的 FOGO，PACS 六对均高，Office-Home 六对均低。PACS 以素描开头的两对也低于逐域重建 Adam。每组只有两颗种子，不能据此断言统计等效或跨任务优越性。

![相对连续 Adam 与 FOGO 的配对差及其分解](matrix_evidence/transfer.svg)

PACS 96 像素开发留出上的结论单独报告。[冻结确认](matrix_balanced_v375/report_zh.md)中，本方法相对默认 Adam 的 AP 提高 3.12 点，DeiT-Tiny 混合训练低 0.59 点，未通过原先的 0.50 点界限。[相同预算选择学习率](matrix_rates_v378/report_zh.md)后原参数仍高 2.96 点，双方同时选择平均权重读出时高 1.82 点。[96 像素 FOGO 对比](matrix_pair_v377/report_zh.md)不能替代上表的上游流程复测。

## 早期有边界版本及其结果

以下 FOGO、类增量和 7B 数据对应早期优化器，与上面的无边界候选分开报告。

[早期方法与结果](matrix_evidence/current_zh.md) · [单文件 PyTorch 实现](matrix_evidence/optimizer.py) · [训练和恢复](matrix_evidence/usage_zh.md) · [数学推导](matrix_evidence/method_zh.md) · [44 篇论文与实验](matrix_evidence/reading_zh.md) · [开发记录](matrix_evidence/README.md)

**用本阶段实际走过的方向，决定下一阶段哪些矩阵更新应当放慢。** 优化器把每 32 步交替分到两个时段，按位移的一致程度给左右方向赋权，每侧最多保留 8 个方向。下一阶段对动量做四轮谱迭代，在保护这些方向的同时，限制更新沿当前总梯度上升。新出现的矩阵没有历史，满足条件时用累计梯度确定参考方向和幅度。

训练器只交给优化器参数、合并后的总梯度、学习率与阶段切换。使用 DER++ 时，原训练器继续管理样本缓存、旧预测和损失。优化器自身不保存样本、标签、特征或单独的回放梯度。全程无回放的训练单独报告。

~~~python
from matrix_evidence.optimizer import ContinualMatrix

opt = ContinualMatrix(model.parameters(), lr=0.1, condition=True, coefficient=0.5)
~~~

这是下图的固定配置 A。按原训练循环反传和裁剪，再调用 `opt.step()`，每个阶段结束时调用 `opt.finish_task()`。不传上述选项仍是早期默认设置。更换可训练参数和保存、恢复状态见[完整示例](matrix_evidence/usage_zh.md)。

## 同一套设置与 FOGO 的比较

![三种训练流程的终点 AP、首学和旧组净下降](matrix_evidence/overview.svg)

[完整数表与实验条件](matrix_evidence/current_zh.md) · [逐组复核](matrix_evidence/fogo_zh.md) · [逐条配对](matrix_evidence/fixed_streams.csv) · [复算图表](matrix_evidence/overview.py)

相同训练器的 14 条开发配对中，13 条终点平均准确率（AP）更高，9 条旧组从首学到终点掉分更少。十类首学和末组分别低 2.80 和 3.80 点。PACS 上 DeiT-Tiny 的增益主要来自首学，旧域净下降还多 0.75 点。各流程复用了开发划分，且项目内的 FOGO 与论文正式数值有差距，不能据此宣称超过论文。

[曲率反例与首学分解](matrix_history_audit_v332/report_zh.md)说明交错位移不能保证找对高敏感方向。[矩阵运动复算](matrix_evidence/motion_zh.md)量化了实际缩步和新增矩阵的干预。[从头训练的 CIFAR-100 与 DER++](matrix_hundred_v259/report_zh.md)另测早期累计参考版，单种子 AP 12.36%，低于原路径法的 15.82%。这条未进入上表。

## 7B 连续视觉问答

[三颗种子的短程终测和位置训练完整一轮的对照](matrix_instruction_location_v342/report_zh.md)。固定 A 与作者公开代码版 FOGO 训练识别 8,192 条、位置 2,048 条，两项均值为 **44.02% 对 42.68%**，三颗种子分别高 1.05、0.97、2.00 点。种子 44 用完 13,460 条位置对话后为 **46.30% 对 43.92%**，位置高 2.99 点，识别高 1.77 点，其中首学高 1.18 点，识别净下降少 0.59 点。加长位置训练的保持证据仍限一颗种子。[种子 43](matrix_instruction_retention_v341/report_zh.md)短程识别首学高 157 题，后续多净失 62 题。

![识别变化与两颗种子完整终测](matrix_instruction_retention_v341/results/retention.svg)

[第一颗种子的训练量对照](matrix_instruction_coverage_v337/report_zh.md)中，[识别只训练 2,048 条时](matrix_instruction_alignment_v335/report_zh.md)，A 在原题上的首学优势为 14.84 点，增加至 8,192 条后缩到 3.91 点。两者均使用 Vicuna-7B、冻结 CLIP、LCS-558K 视觉投影和种子 42。[随机投影首轮](matrix_instruction_pair_v331/report_zh.md)和[公式、代码与实测核查](matrix_instruction_pair_v331/alignment_zh.md)说明了起点、插值、专家秩与冻结配额的影响范围。以上是两任务开发结果，单列于图像分类的 14 对之外，不能直接与 FOGO 论文完整十任务表比较。

[原步幅的历史开关](matrix_instruction_fixed_v338/report_zh.md)从同一次识别首学出发，打开约束时多保住 5 道原先正确题，识别终测多答对 4 题，位置打平。[另留出 2,048 张训练图](matrix_instruction_overlap_v340/report_zh.md)时，默认方法比关闭历史多保住 17 道原先正确题，识别净多对 12 题，位置少对 3 题。[按维数放宽重合](matrix_overlap_v339/report_zh.md)没有带来收益。[缩小步幅的版本](matrix_instruction_history_v336/report_zh.md)开启历史反而损失 1.76 点均值。

## 训练成本

在共享 GPU 7 上，十类 ResNet-18 的 128+32 张合成输入交错计时中，默认 Adam 完整计算步为 **99.97 ms**，A 的实验实现为 **162.31 ms**，约为 **1.62 倍**。训练中优化器状态为 87.25 和 133.03 MiB，A 在阶段切换后压缩到 1.13 MiB。计时不含数据读取、回放抽样、切换和验证。[测量条件与逐块记录](matrix_compute_pair_v329/report_zh.md) · [主要算术量约 1.15 倍的推导](matrix_compute_pair_v329/cost_zh.md)

## 变摩擦 Ant 持续控制

[RL 结果与分析](matrix_evidence/rl_zh.md) · [六种更新的短程对照](matrix_policy_repeat_v353/report_zh.md) · [长程在线与回访](matrix_policy_horizon_v354/report_zh.md) · [投影与历史的分解](matrix_policy_projection_v355/report_zh.md)

从 Adam 提议出发，[十段控制对照](matrix_policy_projection_v355/report_zh.md)每组约 2,000 万步。在一条训练流上，调好 Adam、只作梯度投影、投影与整批历史的新增七段在线回报均值分别为 **1,302、2,322、1,731**，十个地面最终回访分别为 **1,215、1,456、446**。只投影的终点优势主要来自更高首学，旧地面净下降比 Adam 多 294 分。[单行输出同检查点分叉](matrix_policy_isotropy_v356/report_zh.md)解除了过度缩步，末四段在线回报仅从 335 提高到 347。

[两条三地面训练流](matrix_policy_repeat_v353/report_zh.md)上，**仅端点估计**相对 Adam 的终点回报分别高 1,029 和 265，整段在线回报分别低 6 和 11。平均切换早期回报的优势复现，32 步交错的终点优势没有复现。

这些结果使用以 Adam 实际位移为基础的矩阵约束。图像分类的固定 A 在 PPO 首次学习时已失稳。此处没有 FOGO 对照，不能直接与 Nature 的百次运行比较。

## 候选机制和复验

[PACS 的方向对照](matrix_domain_writeback_v345/report_zh.md)补齐了 DeiT-Tiny 的 48 条轨迹。在匹配更新长度和梯度内积时，真实历史相对原提议少损失 1.72 点旧域成绩，平均首学也低 1.17 点，最终 AP 只高 0.12 点。[ResNet-18 的结果](matrix_domain_directions_v333/report_zh.md)更有利，暂不作跨架构归因。

[近期平均](matrix_path_mixture_v323/report_zh.md)在十类种子 73621 上将 AP 从 43.80% 提高到 46.56%，首学从 93.62% 提高到 94.70%。四次均选近期平均，没有证据证明自适应选择在这条流上提供了额外收益。[联合坐标](matrix_affine_repeat_v325/report_zh.md)两颗种子的平均 AP 为 47.39%，相对原更新分别高 2.94 点、低 0.20 点，未通过复验。

[逐行球约束](matrix_row_cross_v288/report_zh.md)在预训练百类无回放的四条内部配对上，ResNet-18 的 AP 从 52.68% 提高至 55.28%，DeiT-Tiny 从 51.525% 提高至 52.565%，后者四次平均遗忘均增加。此项保留为可选设置。下方的详细开发结果保留了不同机制、对照和未通过的实验。

<details>
<summary>展开前期开发记录与分项结果</summary>

### 其他已复核的组合

下表的 AP 是各组在训练结束时的准确率均值，差值以百分点计。每行只比较相同的架构、划分、顺序、训练种子和训练器。这里没有使用正式测试。不同设置之间的数字不作横向排名。

| 训练设置 | 架构 | 配对改动 | 平均 AP | 收益和局限 |
|---|---|---|---:|---|
| [CIFAR-10 外接 DER++](matrix_contrast_repeat_v294/report_zh.md) | ResNet-18 | 双侧历史加行差转向，2 个种子 | 46.02% → 47.12% | 两次均高于原双侧更新。[同角度对照](matrix_turn_repeat_v307/report_zh.md)的均值为 47.80%，目标转向的最差旧组比对照高 3.40 点 |
| [CIFAR-100 无回放](matrix_row_cross_v288/report_zh.md) | ResNet-18 | 新矩阵增加逐行球，2 个类序 × 2 个种子 | 52.68% → 55.28% | 四次均提高，旧组高 2.95 点，末组最差一条低 6.40 点 |
| [CIFAR-100 无回放](matrix_row_cross_v288/report_zh.md) | DeiT-Tiny | 同一改动和四条配对 | 51.525% → 52.565% | 三次 AP 提高，四次 AF 均增加，首学平均提高 2.30 点 |
| [PACS 无回放](matrix_domain_context_v267/report_zh.md) | ResNet-18 / DeiT-Tiny | 同一固定七类训练器，将 FOGO 换为历史调节方案，分别 4 条配对 | 81.55% → 83.26% / 68.60% → 75.07% | 两种架构在全部四条流上都低于项目早期 v209 |

[逐条配对](matrix_evidence/repeated_pairs.csv) · [重复次数、均值和极差](matrix_evidence/repeated.csv) · [终点变化中的首学与保持](matrix_evidence/contribution.svg) · [方向、步长和反例](matrix_evidence/README.md#跨任务表现和归因分开看)

三种设置的收益来源不同，尚未找到在三者上均有稳定增益的附加机制。各次探索的对照、失败、数值核查和原始汇总保留在版本目录中。

**[外接 DER++ 的两颗种子](matrix_contrast_repeat_v294/report_zh.md)**　保留训练器的回放区与损失，只替换优化器。CIFAR-10 从头训练，行差转向将平均 AP 从 46.02% 提高到 47.12%，最差旧组均提高 3.50 点。另一种同时匹配步长和预计下降量的方向对照为 47.41%。[固定类别的跨域训练](matrix_gram_domains_v295/report_zh.md)中未复现转向收益。

**[等长方向对照](matrix_row_length_v291/report_zh.md)**　CIFAR-100 首条无回放流中，在相同状态下匹配新增矩阵的参考长度，逐行求解仍比保留原方向的对照多答对 115 张（ResNet-18）和 122 张（DeiT-Tiny）。卷积网络末组低 4 点。两种模型的实际参数步长仍可能不同。

**[两个顺序的结果](matrix_row_transfer_v279/report_zh.md)**　无回放 CIFAR-100，两条开发序列的平均 AP 从 52.53% 提高到 55.51%（ResNet-18），从 51.59% 提高到 52.68%（DeiT-Tiny）。卷积网络主要减少后续累计损失，Transformer 主要改善首学，平均遗忘增加 1.50 点。[44 篇论文与实验的对应表](matrix_evidence/reading_zh.md)

**[逐行限制新矩阵的参考点](matrix_row_dual_v276/report_zh.md)**　无回放 CIFAR-100 第一条序列，ResNet-18 和 DeiT-Tiny 的 AP 提高 2.02 和 1.30 点，分别达到 56.68% 和 53.78%。ResNet-18 末组低 6.40 点。可在[单文件优化器](matrix_evidence/usage_zh.md)中选用 `condition=True, coefficient=0.5, row_bound=True`。

**[错误流向与接收组](matrix_evidence/README.md#哪些错误随调整发生了变化)**　无回放百类的同一项优化器调整，在两个顺序上都减少了 ResNet-18 误入更早组的错误，但误入更晚组的也变多。DeiT-Tiny 则少了 99 和 124 张误入更晚组的图。[终点计数](matrix_evidence/destinations.csv)区分组别错误和同组内分类错误。

**[终点 AP 的逐项分解图](matrix_evidence/contribution.svg)**　同一项调整在同一条 CIFAR-100 流上都提高了终点。ResNet-18 的主要收益来自后期少丢分，DeiT-Tiny 来自首学提高，随后反而多丢分。[计算方法与配对数据](matrix_evidence/README.md#终点提高来自首学还是保持)

**[在什么时候丢掉旧任务](matrix_evidence/README.md)**　固定同一批旧组，十类外接 DER++ 的双侧历史在再学一组后平均掉了 50.33 点，其中跨组失分增加 41.46 点。无回放百类的主要损失发生在更长的后续阶段。[逐组记录](matrix_evidence/transition_groups.csv) · [切换分解](matrix_evidence/transitions.csv)

**[固定七类的正反域序](matrix_domain_context_v267/report_zh.md)**　无回放 PACS，两个顺序与两颗种子交叉，ResNet-18 与 DeiT-Tiny 的 AP 为 83.26% 和 75.07%。相对同流 FOGO 高 1.71 和 6.47 点，但两模型在四条流中都低于早期的 v209。

[方法推导与有效范围](matrix_evidence/method_zh.md)　[实测历史与阶段数对照](matrix_age_v264/report_zh.md)　[训练流程和逐项证据](matrix_evidence/README.md)

**[单文件 PyTorch 优化器](matrix_evidence/optimizer.py)**　[接入、混合精度与状态恢复](matrix_evidence/usage_zh.md) · [跨架构开发结果](matrix_evidence/README.md)。只传参数与总梯度，任务切换时可压缩历史。普通训练和外部 DER++ 都使用同一接口。CPU 上核对了多层感知机、卷积网络和 Transformer 共 1,482 次参数更新。另在[回归、像素分类与共享词表 GRU](matrix_evidence/resume.py)上核对 FP32 和 FP64 的中途与跨阶段恢复，648 次更新与连续训练一致。

**[无回放 CIFAR-100 的两条开发序列](matrix_transfer_context_v265/report_zh.md)**　调节新增矩阵的对偶正则后，ResNet-18 和 DeiT-Tiny 平均 AP 从 51.48% 和 48.91% 提高至 52.53% 和 51.59%。旧九组均值分别变化 −0.20 和 +2.59 点。卷积网络的平均遗忘增加，Transformer 首学仍弱于 v217 restore。启用该版本时传入 `condition=True, coefficient=0.5`。未调节的默认配置在固定七类 [PACS](matrix_stream_domains_v255/report_zh.md) 的单顺序 AP 为 84.51% 和 76.61%。

**[方向与幅度的配对核查](matrix_direction_v243/report_zh.md)**　保留 DER++ 原训练流程，只换优化器。CIFAR-10 两个开发种子上，双侧历史、同长度与一阶下降量的对照、FOGO 的平均 AP 分别为 46.02%、47.41% 和 31.13%。方向作用在两颗种子间反转，两种候选的首学均比 FOGO 低 2.5 点以上。

**[同能量下增加下降量](matrix_progress_v261/report_zh.md)**　在十类首条开发流上，合计一阶下降量增加 14.32%，首学只提高 0.18 点，AP 下降 5.54 点。[逐条数据](matrix_evidence/runs.csv) · [同流差值](matrix_evidence/paired.csv) · [分组预测数](matrix_evidence/counts.csv)

**[v228 单次开发结果](matrix_trajectory_v228/report_zh.md)**　CIFAR-10 种子 73621，外接 DER++，终点 AP 为 39.10%，比同种子旧 path 高 2.52 点，比旧 free 低 1.90 点。首学 91.26%。[新版优化器](matrix_trajectory_v228/README.md)的全部矩阵更新通过写回检查，历史估计的独立收益尚待验证。

**同一套矩阵更新在两组 CIFAR 类增量开发流上的表现**　[十类](matrix_trajectory_transfer_v227/report_zh.md)与[百类](matrix_trajectory_v226/report_zh.md)的完整路径 AP 分别为 40.29% 和 15.08%，同机 FOGO 为 31.13% 和 8.82%。十类首学低 4.12 点，百类等长对照的末组高 1.50 点。两套设置中，路径交叉项相对仅净位移的收益方向不同。[全部配对与局限](CLASS_IL_zh.md)均基于训练文件内留出、外部 DER++，每数据集两个种子。

</details>

## 项目范围与较早结果

[历史配对结果与退步原因](RESULTS_zh.md)　分开列出 CIFAR 正式测试、PACS 上游评估、无回放类增量与外部 DER++ 组合。

本项目的目标是通用持续学习优化器。允许训练时知道任务切换，优先验证同一套更新规则能否跨架构使用。已有图像方法将响应分给共享骨干和新增分类行，跨模型研究单独检验不依赖这类分工的更新机制。早期的无任务边界研究与负结果保留在各版本目录中。

**优化器与回放的边界**　DER++ 用于比较相同持续学习方法搭配不同优化器的表现。优化器不应读取回放图片、历史标签或分数、回放特征或单独的回放梯度。外部训练器照常形成总损失及梯度。无回放训练与组合实验分开报告。

**PACS 上游无回放复测**　[六对结果与训练划分检查](matrix_domain_test_v214/report_zh.md)。同一 v209 在 96 像素开发流程的优势没有延续到 224 像素的上游流程。ResNet-18 终点 AP 为 82.16%，FOGO 为 87.68%，早期 v169 为 90.14%。输入、批量、步数、域序、分区和归一化统计均有差别。

**六种视觉设置**　[同一 v209 与配对 FOGO 的对照](matrix_dual_hundred_v211/report_zh.md) · [准确率差距何时出现](matrix_dual_hundred_v211/timing_zh.md) · [控制步幅和新增参数分配的十六条干预](matrix_work_split_v212/report_zh.md)。十任务无回放开发流中，恢复随梯度变化的矩阵步幅，再增加新矩阵的更新量，ResNet-18 和 DeiT-Tiny 的 AP 相对 v209 分别回升 12.02 和 10.64 点。新类首学和末组仍未达到早期 v168 的容许范围。

**双侧更新 v209**　[无回放跨架构复核与等步长对照](matrix_dual_transfer_v210/report_zh.md) · [十任务的预测去向图](matrix_dual_transfer_v210/results/groups.svg)。固定七类的 PACS 开发复核，两种架构均通过相对 FOGO 和等步长的判据，终点 AP 分别高 4.85 和 9.87 点。CIFAR-100 逐步增加新类时两者均未通过。ResNet-18 过度偏向早期组，DeiT-Tiny 过度偏向最新组。

[为什么早期版本能超过 FOGO，纯梯度版却退步](matrix_domain_transfer_v208/versions_zh.md) · [相同训练流的 70 条历史记录](matrix_domain_transfer_v208/results/version-runs.csv)

**同版跨任务核对**　[同一更新在不同任务上的对照表](matrix_domain_transfer_v208/report_zh.md) · [全部设置的差值](matrix_domain_transfer_v208/results/overview.csv)。v203 drift 在三种架构、五个无回放视觉设置中都能完成训练，五个设置的平均遗忘均高于对应的 FOGO。[AlexNet 给定任务编号时](matrix_task_transfer_v206/report_zh.md)，最早一组终点准确率为 20.40% 对 66.40%。PACS 的固定七分类头也未显示稳定优势。新一版 [v209 的双侧度量](matrix_signed_metric_v209/method_zh.md)已通过[换坐标](matrix_signed_metric_v209/report_zh.md)和[小模型接口](matrix_signed_metric_v209/integration_zh.md)检查，准确率单独评定。

**独立矩阵优化器的证据**　[v203 的更新方程及普通 PyTorch 接口](matrix_gradient_profile_v203/protocol_zh.md) · [无回放历史结果和五类模型的接入检查](matrix_gradient_profile_v203/scope_zh.md) · [双架构逐任务图](matrix_standalone_v204/results/trajectory.svg)。[v204 的无回放开发实验](matrix_standalone_v204/report_zh.md)复用同一个 v203 drift 更新，ResNet-18 和 DeiT-Tiny 的首学都高于 FOGO，但 AF 分别多 21.01 和 5.07 点，均未通过。最终 AP 分别为 17.08% 对 26.96%、15.58% 对 14.57%。[坐标反号反例](matrix_coordinate_check_v207/report_zh.md)说明列强度不能完整表示带符号的历史方向。

**外部组合**　[相同 DER++ 下的 v203 配对](matrix_gradient_profile_v203/report_zh.md)在百类共享头开发分区上 AP 为 9.87% 对 9.81%，两个种子各胜一次，旧组低 0.24 点。两条规则均未入选。与下方依赖额外回放信息的方向诊断分开解释。

**v197–v202 机制诊断**　[v201 的 14.54%](matrix_reliability_v201/report_zh.md)直接借助了回放前向输入，仅保留为诊断，取消该版本的正式确认。此前[方向对齐](matrix_source_shift_v197/report_zh.md)、[主动进展](matrix_progress_via_shift_v198/report_zh.md)、[响应约束](matrix_conditional_progress_v199/report_zh.md)和[分配时机](matrix_work_timing_v200/report_zh.md)中的在线源间方向也有这一依赖。[十二小时总结与更正](matrix_reliability_v201/cifar_12h_zh.md) · [矩阵公式](matrix_reliability_v201/method_zh.md) · [计数核对](matrix_batch_audit_v202/report_zh.md)

**v193–v196 百类共享头开发诊断**　统一步幅在两个种子的回放旧图上均为 100%，留出旧图平均只有 2.12%，其中 96.20% 被判成最新十类。[切换过程图](matrix_transfer_gap_v196/results/transition.svg) · [回放与留出梯度](matrix_transfer_gap_v196/report_zh.md)。[一维参数联动](matrix_shared_scale_v193/report_zh.md)、[相对响应约束](matrix_relative_response_v194/report_zh.md)和[共同梯度约束](matrix_population_work_v195/report_zh.md)均未满足进一步确认条件。

**v189–v192 机制、更新预算与迁移**　[预算图](matrix_update_budget_v191/results/budget.svg) · [限制更新数](matrix_update_budget_v191/report_zh.md) · [方向与谱度量](matrix_direction_control_v189/report_zh.md)。百类任务增量的训练集留出上，每个任务更新数不超过 FOGO 时，AP 仍高 3.44 点。匹配步幅后方向修正贡献 2.35 点，四次谱项的独立增益未达到要求。直接把任务内位移约束移到两项共享头训练均失利，详见[十类](ten_path_transfer_v192/report_zh.md)和[百类](matrix_switch_probe_v190/report_zh.md)。

**v188 两项 CIFAR 正式测试**　[配对总表](hundred_task_test_v188/cifar_zh.md) · [保持和首学分解图](hundred_task_test_v188/results/cifar.svg) · [百类逐种子结果](hundred_task_test_v188/report_zh.md) · [矩阵更新推导](matrix_signed_response_v185/method_zh.md)。相对同机 FOGO，CIFAR-100 无回放任务增量 AP 从 71.09% 提至 73.87%，四对均提高，AF 从 4.42 降至 1.00 点。评估给任务编号，首学低 0.72 点，相同早停规则下多更新 39.2%。十类共享头和百类任务增量分别采用各自的开发配置，百类共享头重建独立报告。

**v180 CIFAR-10 正式测试**　[结果与边界](cifar_transfer_v180/report_zh.md) · [配对图](cifar_transfer_v180/results/comparison.svg) · [逐种子差值](cifar_transfer_v180/results/paired.csv)。统一步幅的四次谱更新配合 DER++，AP 为 39.31%，同协议 FOGO 为 36.22%。五对的 AP 均提高，AF 平均降低 6.04 点。新组首学低 3.55 点，未满足该项预设。此候选没有跨任务优化器记忆，不能据此证明历史机制或谱处理的独立收益。

**v170 视觉持续学习初版正式结果**　[完整报告](visual_benchmark_v170/report_zh.md) · [CIFAR 逐任务图](visual_benchmark_v170/results/cifar.svg) · [PACS 分组表](visual_benchmark_v170/results/pacs-table.svg) · [配对汇总](visual_benchmark_v170/results/comparison.svg) · [协议差异](visual_benchmark_v170/boundary_zh.md)。38 对均已复算。v169 4 号相对同机 FOGO，在 CIFAR-10 类增量、CIFAR-100 任务增量与百类共享头重建上 AP 分别低 12.67、9.37 和 1.46 点。PACS 的 24 对中有 20 对同时提高准确率、减少遗忘。该版本的结果不支持跨场景优势。

**v175–v179 CIFAR-10 训练集留出复核**　[综合结论](matrix_concordance_v179/cifar_zh.md) · [保持与首学对照图](matrix_concordance_v179/results/comparison.svg) · [四次配对和同幅度普通梯度对照](matrix_scale_v176/report_zh.md) · [v175 因素诊断](matrix_velocity_v175/report_zh.md)。新种子上固定步幅的谱更新 AP 为 41.53%，FOGO 为 36.19%，等幅普通梯度为 41.98%。旧四组多保留 7.00 点，首学低 2.11 点。未能将 AP 增益归给谱处理。保留统一步幅作为迁移候选。此处数值均来自训练集留出。

[v177 历史方向分配](matrix_capacity_v177/report_zh.md)、[v178 最后 32 步读出](matrix_endpoint_v178/report_zh.md)和 [v179 相邻梯度回归](matrix_concordance_v179/report_zh.md)均未通过各自的预设判据。相邻梯度有反向变化，用它调整后续步幅会进一步削弱新类学习。

**v173 CIFAR-10 切换诊断**　[同一状态的配对读出](matrix_displacement_v173/report_zh.md)。两颗训练种子、四次切换，上一组准确率在 32 步后从 95.41% 降到 19.43%。减半累计矩阵位移会牺牲新组，等长改变首个奇异方向也没有通过判据。[v174 均值方向干预](matrix_mean_v174/report_zh.md)能消除固定方向上的矩阵响应变化，但旧类准确率没有改善。

**v172 固定容量的历史方向**　[两种子对照与判据](matrix_channels_v172/report_zh.md) · [数学推导](matrix_channels_v172/method_zh.md)。CIFAR-10 训练集留出实验中，主方法 AP 为 24.28%，相对关闭历史增加 0.62 点。两个种子的方向不一致，停止扩大该版本。

**v171 CIFAR-10 错误分解**　[结果与配对复算](matrix_retention_v171/report_zh.md) · [旧类错误图](matrix_retention_v171/results/partition.svg)。训练集留出的两个种子均复现差距。v169 在旧组内部高 1.13 点，十类竞争时却低 10.86 点。回放梯度下降的比例不足以判断长期保持。后续的 [v172 数学设计](matrix_channels_v172/method_zh.md)与[固定对照](matrix_channels_v172/protocol_zh.md)继续使用训练集留出。

**v169 矩阵内部的路径约束**　[开发复核与早期任务曲线](transfer_matrix_v169/report_zh.md) · [数学推导](transfer_matrix_v169/path_zh.md) · [选择与对照](transfer_matrix_v169/selection_zh.md)。104 条轨迹，四种场景对两位参照通过 2/8 项。十任务的旧类均优于 FOGO、低于 v168。DeiT 相对 v168 在再学一组时多损失 11.75 点，之后仅追回 6.01 点。

**v168 十任务开发复核**　[结果与逐任务曲线](transfer_matrix_v168/report_zh.md) · [方向干预](transfer_matrix_v168/results_c_zh.md) · [跨架构归因](transfer_matrix_v168/allocation_zh.md)。同一配置下，DeiT-Tiny 的百类终点由 v167i 的 20.89% 升至 25.46%，遗忘由 73.77 降至 66.84 点，最早五组仅剩 5.92%。ResNet-18 的终点由 36.02% 升至 48.25%。两种架构的终点均高于 FOGO，只有 DeiT 通过对 FOGO 的放宽门槛。使用训练集留出图像，未读取官方测试集。

**十任务正式结果**　[两种架构的配对表](transfer_matrix_v167i/report_zh.md) · [方法和证据汇总](paper_evidence/v167_zh.md) · [两任务新配对](transfer_matrix_v167g/report_zh.md)。CIFAR-100 两类序 × 两种子，v167i 对 FOGO 的最终准确率在 ResNet-18 高 9.12 个百分点，在 DeiT-Tiny 高 4.54 个百分点。ResNet-18 末组低 7.90 点，未通过可塑性门槛。DeiT-Tiny 通过放宽门槛，平均遗忘仍达 76.94 点。

**v166g 比较优先级**　[四方法总表与逐组图](transfer_matrix_v166j/report_zh.md) 以 FOGO 为主要参照，Muon 与 Adam 为辅助对照。[FOGO 同流比较和失分分解](transfer_matrix_v166i/report_zh.md) 显示，v166g 相对 FOGO 新类高 5.37 点、旧类低 4.00 点、遗忘多 4.35 点。均分差 +0.68 点，95% 配对区间 [−0.29, +1.65]，未通过对 FOGO 的宽松门槛。

**原生矩阵优化器 v166**　[系列结论与核心代码](paper_evidence/v166_zh.md) · [24 组新配对与图表](transfer_matrix_v166g/report_zh.md) · [历史方向对照](transfer_matrix_v166h/report_zh.md)。CIFAR-100 两任务开发集上，v166g 相对 Muon 旧分高 3.62 点、新分高 0.78 点、平均遗忘少 3.42 点。对不读历史的固定日程，均分差为 +0.24 点，区间跨零。此处的 v166g 结论限于两任务开发划分。

**阅读入口**　[算法、训练流程与理论边界](response_optimizer/algorithm_zh.md) · [正式十任务评价协议](cifar100_official_v56/protocol.md) · [测试前冻结的运行清单](cifar100_official_v56/lock.json) · [复算方法](cifar100_official_v56/reproduce_zh.md)

**实验进展**　[v161 系列结论与稳定性、可塑性权衡](paper_evidence/v161_zh.md) · [按问题浏览全部实验](paper_evidence/experiments_zh.md) · [相对 Adam 的六组结果](paper_evidence/assessment_zh.md) · [分开看每个类序](paper_evidence/orders_zh.md) · [同一批旧图上的保持能力](paper_evidence/retention_zh.md)

**v161e 逆序共同下降的独立复核**　[结果与分析](transfer_recheck_v161e/report_zh.md) · [完整表](transfer_recheck_v161e/results/tables.md)。同流 v160e 之上，视觉旧分 +0.93、新分 +0.71、均分 +0.82 点。比 Adam 少遗忘 11.91 点，新分还差 2.27 点。均分比 FOGO 高 4.58 点，遗忘差区间跨零。

**v161d 从末步到首步改向**　[结果与分析](transfer_backward_v161d/report_zh.md) · [完整表](transfer_backward_v161d/results/tables.md)。在原探索组上，主方案相对 v160e 旧分 −0.34、新分 +1.64 点，保留对 Adam 抗遗忘收益的 97.5%。逆序共同下降对照的两项均值分别提高 0.42、0.93 点。

**v161c 新类序复核**　[结果与分析](transfer_confirm_v161c/report_zh.md) · [完整表](transfer_confirm_v161c/results/tables.md)。冻结相对分差方案后，视觉旧分 67.98%、新分 81.87%、均分 74.93%。相比 v160e 旧、新分别高 0.93、0.38 点，9/12 组同升。比 Adam 少遗忘 16.03 点、新分仍低 3.51 点。

**v161b 固定步数的路径改向**　[结果与分析](transfer_path_v161b/report_zh.md) · [完整表](transfer_path_v161b/results/tables.md)。四批放宽 gate 均通过。相对同流 v160e，主方案视觉旧分 +0.78、新分 −0.16 点。把 F 上的分差与 Adam 对齐的对照旧分 +0.71、新分 +0.28 点，单独在新类序复核。

**v161 保留旧方向的局部收益**　[结果与分析](transfer_reserve_v161/report_zh.md) · [完整表](transfer_reserve_v161/results/tables.md)。四批放宽 gate 通过。在 v160e 的 12 组视觉开发类序上，新分与 Adam 的差从 4.09 缩到 1.33 点，少遗忘的收益却从 13.55 降到 7.04 点。24 条中 15 条没有通过原步长验收。

**v160e 重算矩阵旋转方向的独立复核**　[结果与机制](transfer_repeat_v160e/report_zh.md) · [逐模型完整表](transfer_repeat_v160e/results/tables.md) · [与 Adam 的差值](transfer_repeat_v160e/results/paired_base.png) · [与 FOGO 的差值](transfer_repeat_v160e/results/paired.png)。四批放宽 gate 通过。新类序上的两任务视觉均分 73.99%，相对 Adam +4.73 点，少遗忘 13.55 点，新分低 4.09 点。相对 FOGO 均分高 4.07 点，新分高 4.44 点，遗忘差 −0.55 点的区间含零。对 FOGO 的均分优势集中在 DeiT，Qwen 的旧分仍低。

**v160d 旧教师分解**　[36 条机制诊断](transfer_evidence_v160d/report_zh.md)显示，去掉教师对旧组总概率的保护后，12 组的视觉旧跨组错误全部增加，平均多 5.27 点。把这一信号移到已经拟合过的当前样本，旧分 +0.24、新分 −0.17 点，均未稳定改善。

**v160c 一致性限幅和反复求解**　[36 条同流诊断](transfer_stable_v160c/report_zh.md)中，主方案四批均通过放宽 gate，相对 v160 的视觉新分 +0.65、旧分 +0.05 点。保持原幅度并反复重算的对照让对 FOGO 的遗忘差降至 1.65 点，同时新分仍高 2.42 点。这一发现需要新类序检验。

**v160b 新类序复核**　[36 条主线与 24 条视觉 FOGO](transfer_replication_v160b/report_zh.md)再次通过四批放宽 gate。相对 v159d，视觉旧分 +3.31、新分 −1.90，均分 +0.70 点。与 FOGO 的遗忘差从 10.30 缩至 6.99 点，新分仍高 5.14 点。均分高 1.04 点，配对区间含零。

**v160 保护旧类与新类的竞争边界**　[结果和消融](transfer_competition_v160/report_zh.md) · [矩阵旋转与类响应](transfer_competition_v160/method_zh.md) · [复算](transfer_competition_v160/reproduce_zh.md)。36 条开发轨迹的放宽 gate 4/4 通过。两个视觉模型等权后，旧分相对 v159d +4.41、新分 −0.82、均分 +1.80 点。相对 FOGO 的遗忘差距从 10.67 缩至 6.26 点，仍有 8.03 点新分优势。去掉教师后，旧类压缩统计在多数视觉轨迹上预测错了风险变化方向。

**v159e 与 Muon、FOGO 的配对比较**　[三种模型的完整结果](transfer_compare_v159e/report_zh.md) · [均值与标准差](transfer_compare_v159e/results/tables.md) · [复算方法](transfer_compare_v159e/reproduce_zh.md)。CIFAR-100 两任务开发集上，12 个类序的 ResNet-18 与 DeiT-Tiny 等权均分为 v159d 66.45%、Muon 65.11%、FOGO 65.45%。对 FOGO，v159d 新分高 8.84 点、旧分低 6.85 点，均分差的配对区间包含零。Qwen LoRA 上 v159d 均分低于 Muon 2.14 点，FOGO 的语言适配首任务全部零分。

**v159 直接限制分类边界损伤**　[原始方案](transfer_boundary_v159/report_zh.md)在四轮 90 条配对中，相对同流 v158c 的旧分 +0.020、新分 +0.062、均分 +0.041 点。随后测试了[净错误上界](transfer_signed_v159b/report_zh.md)与[教师联合求解](transfer_joint_v159c/report_zh.md)。[36 条独立复核](transfer_confirm_v159d/report_zh.md)中，净上界与教师联合求解四批都通过放宽 gate，相对 v158c 旧分 +0.191、新分 −0.120，未复现新旧双增。

**v158 旧教师收益约束下的旋转重分配**　[主实验](transfer_exchange_v158/report_zh.md) · [纠错补验](transfer_recovery_v158b/report_zh.md) · [整数求解与三轮汇总](transfer_integer_v158c/report_zh.md)。原方案 54 条都保持教师预测收益，均分相对普通训练提高 1.15 点，相对逐平面保护仅多 0.006 点。扩大离散求解范围的双约束方案在最后 18 条上相对直接平均旧分 +0.46、新分 +0.20、D 跨组 +0.17 点。相对普通训练新分仍低 0.14 点。

**v157 跨任务竞争方向能否迁移**　[两批 18 条配对](transfer_consensus_v157/report_zh.md) · [九条新流的独立等幅复核](transfer_matched_v157b/report_zh.md)。互评校准主方案旧分 +3.03、新分 −0.10，均分 17/18 条提高。两批均通过放宽后的探索标准，跨组迁移未稳定改善。独立复核中逐平面取低值相对直接平均使新跨组多 0.66 点、旧分少 1.39 点，逐矩阵等幅诊断后跨组多 0.31 点。

**v156 稳定性与可塑性怎样取舍**　[按冲突纠偏的九条配对](transfer_residual_v156/report_zh.md) · [事前分层判据](transfer_residual_v156/protocol.md) · [三批共同对照](transfer_residual_v156/results/across.csv)。旧分 +3.84，新分 −0.06，均分 +1.89。八条均分提高，三类模型和三组类序的均分都提高。相对同批 v154 仅多 0.056 点。保留研究方向，新增记忆与边界保护的独立贡献未获支持。

**v155 旧判别方向与新任务的两条边界**　[九条配对与取舍分析](transfer_memory_v155/report_zh.md) · [类别方向记忆和多目标求解](transfer_memory_v155/method_zh.md)。旧组内 +1.16，旧完整 +2.10，新完整 +0.42。九条新旧均分均提高，一条新旧同时提高。最差新分 −2.80，平均收益未超过同批 v154。原判定和事后取舍分析分开报告。

**v154 旋转能否共同改善新旧任务**　[四轮结论与失败案例](paper_evidence/boundary_zh.md) · [新种子与离线诊断](transfer_cone_v154/report_zh.md) · [求解上界](transfer_cone_v154/method_zh.md)。不回看旧样本的主方案旧分 +3.57、旧组内 +2.01、新分 +0.63。仅三条新旧同升，两条 DeiT 超限，平均分未超过直接等权。

**v153 消去共享偏移**　[两批共 18 条 v151 配对](transfer_profile_v153/replication_zh.md) · [新目标的九条独立种子](transfer_profile_v153/report_zh.md)。v151 旧分 +3.22，旧组内 +1.13，新分 −1.11。额外保护没有超过平均交叉熵对照。仅在辅助目标中消去共同偏移后，新分 +1.09，旧分只剩 +0.20，三类模型未同时达标。

**v152 分离排序与组间偏移**　[同批重演](transfer_ranking_v152/report_zh.md)。v151 的九条流上，组间排序 AUC 都提高，平均 +0.53 点。普通模型仅加新训练样本估计的偏移，旧分就提高 3.10 点。旋转后去除该偏移，旧分 −0.47、新分 +0.61。

**v151 新任务逐样本边界**　[配对结果](transfer_boundary_v151/report_zh.md) · [弦坐标约束](transfer_boundary_v151/method_zh.md)。九条新种子在普通训练终点干预一次，旧分 +3.07、旧组内 +1.16、新分 −1.13 个百分点。独立面板翻错率从原旋转的 2.30% 降到 0.74%，仍有四条新分跌超 1 点。旧条件教师没有可见的额外收益。

**v150 限制新输入上的旧类竞争**　[终点结果与分解](transfer_pressure_v150/report_zh.md) · [目标与离散求解](transfer_pressure_v150/method_zh.md)。九条新种子开发流中，全局线性对照保留约 95.5% 的平均旧分增益，新分损失从 1.40 减至 0.49 点，仍有三条跌超 1 点。主方案一次校正后仅一条写入，旧分 +0.44、新分 −0.31，停止扩跑。

**v149 旋转距离与教师信号**　[重演归因](transfer_scale_v149/report_zh.md)。同一批模型在三个位置即时旋转累计位移，旧分 +3.01、新分 −1.78。把累计旋转缩到与单步相同的权重改动距离，旧分只多 0.04 点。只看组内条件分布有旧新同升的信号，但未达到进入独立验证的判据。

**v148 等距离旋转重分配**　[动机与约束推导](paper_evidence/rotation/README.md) · [五组配对结果](transfer_balance_v148/report_zh.md)。在九条两任务开发流的两个独立切点各校正一次，五步后旧分 +0.03、新分 +0.07，终点为 −0.40、−0.02 个百分点。风险面板的改善没有稳定迁移到独立样本，停止这一候选的全程扩跑。

**历史旋转、动量和累计漂移**　[七轮机制实验](paper_evidence/dynamics_zh.md) · [统一递推](transfer_transport_v144/method_zh.md) · [联合写入](transfer_transport_v144/transport.py) · [单步响应](transfer_impulse_v145/report_zh.md) · [累计撤回](transfer_release_v146/report_zh.md) · [历史方向对照](transfer_history_v147/report_zh.md)。在 v144 的相同梯度序列上，旋转经动量传播后的累计量与即时修正和的范数比中位数为 9.63。实际训练会重算梯度，最终方向仍会变化。v147 的九条配对都减少了沿旧任务方向的参数回退，旧分 +1.82、新分 −0.41 个百分点，未通过跨模型性能标准。

**训练内矩阵旋转**　[周期写回](transfer_online_v138/report_zh.md) · [逐步旋转](transfer_step_v139/report_zh.md) · [同时保护两种分类目标](transfer_joint_v140/report_zh.md)。逐步旋转的一阶约束全部通过，新任务准确率仍会下降。在四条新图像流上，同时保护当前十类和全部已见类后，最差新分降幅从 7.40 缩小到 1.20 个点，平均旧分增益从 +2.25 降至 −0.25 个点，未通过联合要求。

**只用新样本选择方向**　[交叉熵保护](transfer_guard_v136/report_zh.md) · [分类余量保护](transfer_margin_v137/report_zh.md) · [逐流对照图](transfer_margin_v137/results/compare.png)。任务边界模型在新输入上提供方向信息。改用余量约束后，16 条开发轨迹中 15 条少遗忘，平均旧分 +2.29、新分 −0.18 个点。两条 Qwen 新分下降超过 1 点，ResNet 未达到旧分门槛。

**固定奇异值与遗忘**　[左右奇异向量旋转实验](transfer_rotation_v135/report_zh.md) · [配对图](transfer_rotation_v135/results/paired.png)。重新访问旧训练样本选双侧旋转方向时，16/16 条有效轨迹少遗忘，平均旧分提高 9.41 个点，新分下降 3.15 个点。仅靠边界旧梯度未稳定超过随机对照，停止扩大训练。

**累积谱与遗忘**　[三模型、三优化器的两任务实验](transfer_spectrum_v134/report_zh.md) · [谱和性能轨迹图](transfer_spectrum_v134/results/trajectories.png) · [完整对照](transfer_spectrum_v134/results/tables.md)。保持各矩阵位移的 Frobenius 范数，分散谱能量后，图像的 12 条轨迹旧分全升，新分 10 条下降。匹配学习程度后累计集中度与单步集中度均只命中 5/8。语言 FOGO 迁移设置首任务未学会，不能解释为零遗忘优势。现有证据不足以支持按累计集中度控制通用更新。

**已知边界的跨模型风险估计**　[曲率预测实验](transfer_curvature_v133/report_zh.md)在 ResNet-18、DeiT-Tiny 和 Qwen LoRA 的六条开发流上比较 144 个候选更新。动态估计判断旧损失升降的平衡准确率为 73.10%，固定旧梯度为 74.54%。分歧保护额外拦下 2 次损害，同时误拒了另外 24 次有益更新。未进入优化器性能训练。

**跨模型补偿**　[五类模型的单种子初筛](transfer_pilot_v130/report_zh.md)仅 ResNet-18 通过。在[两个新种子的配对实验](transfer_direction_v131/report_zh.md)里，原方案在 ResNet-18 上的补偿收益没有复现。新方案把旧损失梯度作为约束，在所有可写层间分配补偿。五类模型均未通过预定条件。实际写入的八次补偿都预测旧任务损失会下降，实测却全部上升。[逐条复核](transfer_attribution_v132/report_zh.md)追踪了这个偏差。以上均为两任务开发实验，未替换下列正式十任务候选。

**CIFAR-100 官方测试集**　[一页四方对照 PDF](paper_evidence/shuffled/comparison.pdf) · [CSV 和标准差](paper_evidence/shuffled/comparison.csv) · [无回放正式报告](cifar100_official_v56/report_zh.md) · [预定检验](cifar100_official_v56/results/shuffled/decisions.md) · [时间、状态和消融](paper_evidence/shuffled/tables.md)

![四种优化器在不同训练设置和分类头下的结果](paper_evidence/shuffled/comparison.png)

无回放的 12 个新类序中，OptCL 的最终准确率在原始训练头和共同读出下分别达到 **43.43% 和 58.91%**，比同设置 FOGO 高 16.94 和 29.18 个百分点，两个比较均为 12/12 次胜出。但同头比较时，OptCL 学习新组的准确率较低。两部分都提前固定的日程在共同读出下达到 59.13%，未能证明在线求解对分类有独立收益。参见[预测流向](cifar100_official_v56/results/shuffled/competition.pdf)、[保持与首次学习分解](cifar100_official_v56/results/shuffled/decomposition.md)和[代理代价的精确检验](cifar100_official_v56/results/shuffled/geometry.md)。组合表和无回放测试用不同类序，只在各自设置内比较。

**CIFAR-100 正式组合表**　[Adam、Muon、FOGO、OptCL 四方结果](cifar100_combinations_v103/report_zh.md) · [共同统计读出](cifar100_combinations_v103/results/within.pdf) · [原始训练头](cifar100_combinations_v103/results/raw.pdf)。三个新类序、每序两个种子。EWC 下 OptCL 两种读出的最终准确率都最高。DER++ 使用共同读出时 OptCL 为 58.12%，使用原始训练头时 Adam 为 56.30%、FOGO 为 54.91%、OptCL 为 52.91%、Muon 为 52.85%。低遗忘不能单独证明旧类最终更强。

**旧图保持**　在双方首次学完时都答对的旧图里，OptCL 采用共同读出时，无回放的每个新类序在最后至少比 Adam 多答对 1,451 张，比 FOGO 多答对 217 张。这是从 9,000 张旧图的[分组计数推导的下界](paper_evidence/retention_zh.md)。原始头和 DER++ 尚无这个保证。各设置下首次学完的平均准确率都低于同读出的 Adam。

**与 FOGO 的关系**　[逐项对应的实验问题、消融与效率口径](paper_evidence/README.md)。早期版本的 PACS 组合表在修订版为表 4。原代码与论文附录有几处设置差异，均按各自实际运行协议说明。

正式评价固定使用 CIFAR-100 原始训练集 50,000 张、官方测试集 10,000 张。12 个新排列作为主要配对，固定排列的 6 次重复单列。共同读出和原始头必须同时比较。这里的 FOGO 是同训练流的预训练适配，与原论文从头训练、带回放的实验有明确的[协议差异](response_optimizer/position_zh.md)。

### 对照与跨模型问题

- **是否需要实时计算**　[固定日程举例](response_optimizer/schedule_example_zh.md)说明每轮参数插值、与学习率的区别，以及同时固定长期和临时位移的控制组。
- **是否能与其他方法搭配**　[最初三种优化器与 EWC、DER++](cifar100_combinations_v102/report_zh.md)使用 3 个新类序和每个类序 2 个训练种子，分开报告共同统计读出与训练头。原表[首个类序的中期查看](cifar100_combinations_v102/execution_zh.md)后，另行锁定[同设置 Adam 补充对照](cifar100_combinations_v103/protocol.md)。四方表保留原有全部训练。
- **能否适配固定词表**　[统一接口与接入示例](response_control/README.md) · [量化误差、累计响应和上界](response_control/theory_zh.md) · [ResNet-18 与 Qwen2.5-1.5B 的开发协议](transfer_study_v104/protocol.md)。这项检验使用独立候选，不能把图像主线的正式结果直接归给这一版本。
- **固定秩如何影响写回**　[两个误差的共同折衷与低秩代价](response_control/maps_zh.md) · [同一模型中的配对检验](transfer_study_v106/protocol.md)。比较直接在固定秩下求解、事后截断、等权及移除输入信息。
- **逐步保护是否足够**　[历史梯度](transfer_study_v104/report_zh.md)、[固定秩代价](transfer_study_v106/report_zh.md)和[双侧投影](transfer_study_v108/report_zh.md)均未通过两个模型的联合开发要求。仅在 Qwen2.5-1.5B 上预测意图代号，不代表开放生成能力。
- **可逆写入**　[开发筛查](cifar100_storage_v110/report_zh.md)和[六个新类序的复核](cifar100_storage_confirmation_v111/report_zh.md)将临时部署的备份从 42.65 MiB 降到 1.93 MiB。计入共同读出，额外状态从 48.14 降至 7.42 MiB。[分块计算](cifar100_workspace_v118/report_zh.md)将训练峰值从整向量压缩的 1,412.23 MiB 降至 767.09 MiB，约等于未压缩版。正式表仍列原实现的实测成本。
- **漂移与分类**　[旧组误差估计](cifar100_deploy_v112/report_zh.md)漏掉了[共同移动](cifar100_drift_check_v120/report_zh.md)。[修正后再训练](cifar100_shift_v121/report_zh.md)的 AP 只提高 0.05 个点。[精确反例](paper_evidence/moment_limit/README.md)给出二阶统计相同、分类效果相反的两个历史。[完整入口特征诊断](cifar100_information_v128/report_zh.md)也只猜对 8/23 次旧类准确率变化的方向，停止这条记忆扩充路线。
- **参数撤回后的动量**　[测量旧动量](cifar100_momentum_v122/report_zh.md)后，在十任务上[实际投影 Adam 一阶状态](cifar100_state_v124/report_zh.md)。相对保留动量，共同读出 AP 低 0.03 个点，原始头低 0.80 个点，未通过开发要求。
- **低秩微调**　[逐例保护](transfer_study_v114/report_zh.md)和[限制每步更新](transfer_study_v116/report_zh.md)均未通过跨模型要求。[拆分 LoRA 输出限制](transfer_geometry_v126/report_zh.md)恢复了新意图学习，旧九组最终只有 0.58%，低于 AdamW 的 0.96%。仍缺少通用于图像和语言的证据。

## 十任务类增量研究

当前方向是在训练中按轮次执行响应分配。先由 Adam 提议参数，从后向前依次替换三个网络段来分解对输出的影响，估计其中哪些变化可被分类行吸收，再解一个带盒约束的三维凸问题。共享参数写回后，在真实表示上拟合候选分数。训练分类头只允许改新增十行。另设独立的全类别岭读出，每个对照共享相同规则。

- [实现与入口](response_optimizer/) · [条件响应上界、证明与反例](response_optimizer/geometry_zh.md) · [和 FOGO 及相关工作的区别](response_optimizer/position_zh.md)
- [两任务方法扩展到十任务的失效](cifar100_stream_v33/report_zh.md) · [反馈修正的局限](cifar100_feedback_v34/report_zh.md) · [候选分数转移](cifar100_transfer_v35/report_zh.md) · [统一读出](cifar100_joint_v38/report_zh.md)
- [标量分配](cifar100_innovation_v39/report_zh.md) · [三段响应分配](cifar100_secant_v40/report_zh.md) · [平均保留率对照](cifar100_schedule_v41/report_zh.md) · [历史分布预测](cifar100_support_v42/report_zh.md)
- [十任务优化器参照](cifar100_reference_v36/report_zh.md) · [修正频率](cifar100_interval_v43/report_zh.md) · [遗忘分解](cifar100_accounting_v45/report_zh.md) · [竞争约束](cifar100_competitive_v46/report_zh.md) · [缩减面板](cifar100_panel_v47/report_zh.md)

### 主要开发证据

在开发种子 316100、类序 42 上，三段历史响应分配的原始头准确率为 51.42%，同设定 FOGO 预训练适配在两次运行中为 30.54% 和 30.30%，Adam 为 19.76%。三段分配加联合读出为 58.98%，冻结特征加同一读出为 52.62%。这一序列用于方法探索，不能作独立统计推断。参照的复算差异和必须同时报告两种头的原因见[原样复算](cifar100_readouts_v49/report_zh.md)和[确定性更新核对](cifar100_repeat_v60/report_zh.md)。

在[另外六条开发序列](cifar100_orders_v44/report_zh.md)上，实时分配的平均 ACC 达到 58.62%，较冻结特征提高 6.00 pp。但第十组比原始 Adam 低 8.43 pp，未通过可塑性要求。[提前固定的逐轮日程](cifar100_schedule_v52/report_zh.md)达到 58.98%，不能把所有收益归到自适应系数。

从训练时的响应到统一预测，后续依次检验了三个问题。

1. [当前组留一约束](cifar100_floor_v57/report_zh.md)能提高新组准确率，旧组损失很大。共享位移是否一定要累积到下次训练，见[两种时间尺度](cifar100_dual_v58/report_zh.md)。
2. [历史矩正交运输](cifar100_transport_v62/report_zh.md)在相同权重上改变了旧新折衷。需要在同读出下区分校正和优化收益。参见[转动导数和误差界](cifar100_frame_v64/theory_zh.md)与[独立配对协议](cifar100_replication_v65/protocol.md)。
3. [逐批重算](cifar100_recompute_v51/report_zh.md)能否节省状态，训练辅助梯度和历史项能否改善共同预测。另见[二元竞争](cifar100_contrast_v48/report_zh.md)、[去均值干预](cifar100_residual_v53/report_zh.md)和[旧特征能量惩罚](cifar100_exclusion_v55/report_zh.md)。

在[新的六序列开发确认](cifar100_replication_v65/report_zh.md)中，双时间尺度与类内运输组合的最终 ACC 为 59.45%，同读出高于冻结特征 6.83 pp。临时位移使第十组提高 4.60 pp，但仍比原始 Adam 低 2.33 pp，未通过预设最低要求。预置长期日程在这批序列的 ACC 高出 0.82 pp。为区分不同收益，另有[同时固定两部分](cifar100_controls_v69/report_zh.md)的对照与[日程可替代性的数学下界](cifar100_official_v56/schedule_zh.md)。

补充诊断包括[旧输入漂移预测](cifar100_drift_v67/report_zh.md)、[翻转一致性](cifar100_orbit_v68/report_zh.md)、[上轮与本轮更新分开分配](cifar100_history_v71/report_zh.md)、[分段临时位移](cifar100_deployment_v72/report_zh.md)、[以候选分类行作为拟合中心](cifar100_transfer_v73/report_zh.md)和[运输时保护新增类函数](cifar100_invariance_v76/report_zh.md)。这些记录同时保留代价下降但准确率未提高的情形。

### 正式候选锁定后的独立开发研究

以下尝试只用开发数据，均不参与正式评价的选择。对同一开发流反复探索不能视作独立统计证据。

- [任务内与跨组错误分解](response_attribution/README.md) · [共享判别读出](cifar100_pairs_v90/report_zh.md) · [延迟转移](cifar100_lag_v92/report_zh.md) · [历史分类余量](cifar100_geometry_v94/report_zh.md) · [局部保真与整网的反例](cifar100_fidelity_v96/report_zh.md)。
- [扩展新行并控制旧组中心](cifar100_centers_v98/protocol.md)与[跨组区分方向](cifar100_tangent_v100/protocol.md)分别预设了同轨迹读出对照和等角镜像对照。

- [逐个历史任务的相对风险](cifar100_strata_v81/report_zh.md)在 135 次更新中全部改善最坏的代理代价，但 ACC 低 0.18 pp。限制旧分类行的响应仍不足以处理组间竞争。
- [不可同时满足的组间要求](cifar100_conflicts_v85/report_zh.md)给出原分数表上任意常量组偏置的上界。按主要读出观察，1,481 张的组内与统一预测差距中至少 1,076 张无法净挽回。进一步尝试[保持梯度内积的半角旋转](cifar100_rotation_v86/report_zh.md)，ACC 与原版持平，完整转角有明确的数值与学习失败。

### PACS 的迁移检验

PACS 使用共享七类头和项目划分，不与 CIFAR-100 的类增量数字混合。[固定入口](pacs_response_v50/report_zh.md)、[滚动入口](pacs_motion_v59/report_zh.md)、[跨轮误差回送](pacs_carry_v63/report_zh.md)、[历史支持估计](pacs_overlap_v66/report_zh.md)和[联合补偿](pacs_joint_v70/report_zh.md)都未能同时满足新域学习和旧域保持的校准条件。

[训练与部署分离](pacs_shadow_v77/report_zh.md)减轻了反复回退导致的学习不足。[归一化最大风险](pacs_relative_v79/report_zh.md)和[真实网络探针](pacs_realized_v83/report_zh.md)进一步定位了分配误差。[只对降低余量的变化定价](pacs_directed_v88/report_zh.md)恢复了新域学习，但 AF 为 5.39 pp，高于 FOGO 的 5.17 pp。没有进入这条路线的独立训练种子确认和四域测试主表。

## 早期 CIFAR-100 两任务实验

**v32 在前两任务的独立训练种子确认中达到预设目标。** 在每个卷积层按当前批次逐类保留 Adam 候选步的平均响应，同时压低旧类基上的更新。六个新种子、两个顺序，原始分类头下 12 对旧类末轮全部提高，均值从 68.68% 升至 73.82%（+5.13 pp，95% 区间 +3.35 至 +6.92），新类末轮低 0.28 pp，轮均低 0.31 pp。第二阶段训练耗时约为 Adam 的 2.56 倍。方法需要任务边界，结果基于固定划分的开发集。[完整报告、消融及局限](cifar100_classwise_v32/report_zh.md) · [优化问题与闭式解](cifar100_classwise_v32/method_zh.md) · [六种子配对](cifar100_classwise_v32/confirmation/paired.md)

同一批确认实验中，v32 配合 v27 的分类头修正，旧类和新类末轮为 79.05% 和 83.23%。对照 Adam 也加相同分类头修正后，v32 的旧类收益为 3.63 pp。[四组配对比较](cifar100_classwise_v32/confirmation/components.md)

在相同 Adam 轨迹上，使用切换时的训练特征估计新旧组判别方向，再匹配新训练流的标准化组间余量。六个新种子、两顺序平均，旧类从 64.78% 提高至 69.38%，新类末轮从 84.92% 提高至 85.48%，新类轮均低 0.52 pp。直接预测通过，额外的偏移诊断有两处邻域门槛超过可达上限。收益来自分类头，骨干的梯度保持相同。[六种子报告](cifar100_margin_v27/report_zh.md) · [跨时点统计失效](cifar100_competition_v25/report_zh.md) · [均值漂移补偿](cifar100_transport_v26/report_zh.md)

CIFAR-100 默认沿用 PyCIL `finetune` 的类增量协议。每任务新增 10 类，扩展分类头并复制旧行，训练交叉熵只覆盖当前 10 类，评估在全部已见类中预测。项目保留 Adam、ImageNet 预训练 ResNet-18 和每任务 15 轮的训练设置。前两任务正反顺序平均，Adam 的旧类/新类准确率为 64.60%/84.30%，20% 谱预算为 64.40%/83.10%，硬投影为 64.90%/70.40%。两种投影均未达到开发门槛。正序学完十个任务后，Adam 的 100 类准确率为 19.76%。数字来自单种子开发集。[配对结果与十任务 Adam 矩阵](cifar100_pycil_v23/report_zh.md)

在固定的四个末轮模型上，给两种方法分别选择最有利的全局分数偏移。达到相同的新类准确率门槛时，20% 谱预算的旧类准确率比 Adam 正序低 1.40 pp、反序低 1.00 pp，两个邻近门槛的方向也一致。[完整曲线与逐图分数](cifar100_offset_v24/report_zh.md)

历史实验采用固定 100 类头并在全部 100 类上算训练交叉熵。在相同的每任务 10 类划分中，这一设置的 Adam 旧类准确率为 0.20%。[历史 10 类/任务实验](cifar100_ten_per_task_v22/report_zh.md) · [历史 50 类/任务实验](cifar100_two_task_v21/report_zh.md)

## v0.20 PACS 全层谱加权累计响应预算

18 条同检查点配对续训中，秩 32、20% 响应预算相对 Adam 的旧域最终准确率低 0.49 个百分点，新域高 0.16 个百分点。Photo→Sketch 三个种子都到第 5 轮才触发，Sketch→Photo 全程未触发。等容量硬投影在每一对都提高旧域保持，平均提高 4.40 个百分点，但新域末轮低 1.58 个百分点。[完整配对结果与触发记录](pacs_spectral_v20/report_zh.md)

## v0.19 PACS 全网分类余量梯度

从原六个检查点分别续训余量法和同学习率 Adam。余量法旧域最终平均低 0.50 个百分点，新域最终高 0.03 个百分点，未通过开发门槛。末轮 168 个写入点均被预测达到余量预算，实际有 20 个低于预算，其中 5 个已错分。[六对结果与机制诊断](pacs_margin_v19/report_zh.md)

## v0.15 可靠度、曲率与历史预算的单步更新

256 个确认种子中，完整算子相对强 Adam 的归一化新任务收益提高 0.07958，相对同信息曲率信赖域下降 0.01905，真实旧风险超限 0/256。30°、60° 错位组显示完整矩阵优于逐方向收缩。当前算子触发 P1 停止条件，后续多步、压缩和 PACS 实验未启动。[冻结实验、完整结果与修复组](rco_operator_v15/README.md)

## v0.14 在写入时验收首锚

64 个新配对种子中，原验收、漂移修正、目标响应验收的三项成功数分别为 48、48、54。目标响应验收新增 7 个成功、丢失 1 个（双侧精确 McNemar p=0.0703），保留旧队列此前新增的全部 18 个成功。成功率及实际耗时仍未达到预设门槛。[实验报告与全部结果](acceptance_v14/README.md)

## v0.13 二维联合回归提名

保留 v0.12 的联合验证器，单独将提名替换为二维联合回归。在 64 个新种子上，旧阶段写入首锚从 42/64 增到 64/64，三项达标从 34/64 提高到 46/64（新增 18、丢失 6）。新提名下 12 个写入时风险超阈的首锚均未三项通过，成功率与耗时仍未过线。[配对结果与写锚风险诊断](nomination_v13/README.md)

## v0.12 二维联合回归验证器

只替换在线准入的验证器，64 个新种子的三项同时成功从 4/64 增至 44/64。联合回归减少了对已学候选的误拒，平均步数和持久状态通过门槛；成功率与累计时间仍未通过。[配对实验与诊断](validation_v12/README.md)

## v0.11 同一层内的部分巩固

在双卡上完成 64 个配对种子的矩阵实验和四项压力诊断。白化残差门控在切换前仅覆盖 46 个已学强方向中的 4 个。512 步内，五组都未同时学会弱方向和新任务；在独立校准的 1,024 步复核中，白化门控同时保住强方向并学会弱方向与新任务的比例为 4/64，真实方向 oracle 为 60/64。[协议、报告与逐步结果](partial_v11/README.md)

## v0.10 隐藏任务边界下的在线巩固

普通双方向矩阵回归中，用新鲜训练批次的预测误差触发响应保护，两种干扰下都在 32/32 个独立种子上及时巩固，达到相同新任务目标时旧损失约为 0.00025。短任务与弱输入方向均未学会，从初始化到目标的实际训练耗时约为 Adam 的 1.32 倍。监督信号、逐方向学习和观测开销仍限制向网络层推广。[实验报告、冻结协议和逐种子结果](matrix_v10/README.md)

## v0.9 区分方向容量与可观测性

在 256 条新配对流上，原 v0.8 的随机有限批次已经向聚合梯度暴露第二条旧敏感方向：同一增量估计器从秩一扩到秩二后，该方向覆盖从 0.000440 增至 1.000000。精确批内抵消时，聚合梯度秩二记忆仍无法看到该方向，逐样本梯度可以；在零噪声且完全拟合时，两类损失梯度都为零，只有输入统计仍能识别。该输入二阶矩在本线性平方回归中等于 Hessian，不能直接推广为一般神经网络的等式。

共同检查点、冻结记忆的第二方向干扰诊断中，二维批梯度记忆配合动量在新损失到 0.10 时的旧损失为 0.00000182，达到目标用 25.50 步；配合度量约束 Adam 同样保持旧损失，约用 3.00 步。普通 Adam 为旧损失 0.03607749、约 2.04 步。插值点与实际离散迭代结果均已报告。完整保护不必继承普通动量的慢速度，但仍有更新数代价。

本轮使用已知边界冻结/解除记忆，参数空间 Adam+秩二基约为四个参数向量，属于超预算诊断。下一步建议保留完整 Adam，并研究逐层输入低秩记忆、压缩响应锚及延迟巩固；其在线管理、状态预算和实际耗时尚未实测。

[Pro 复核与机制建议](OptCL_Pro复核与v09判别实验_2026-12-07.md) · [复现入口](observability_v09/README.md) · [冻结协议](observability_v09/protocol.md) · [完整结果](observability_v09/results/summary.md) · [下一阶段门槛](observability_v09/next_stage_gate.md)

## 早期路线

当数据流改变时，旧动量可能在若干步内继续把参数推向错误方向。RCO v0.2 先研究何时有足够证据修正动量步，再检验修正能否加快当前学习并保持历史能力。后续兼容任务探针把更新门控与历史敏感方向表示分开研究。

## v0.3 门控验证结果

每个场景使用 512 条校准流，另用 1,024 条保留流评价。在 β=0.9、64 维、初始 SNR=1 时，即时方向 t 检验得到如下结果。每个数字统计至少触发一次的评价流数。

| 场景 | 窗口 | 告警流数 |
| --- | --- | ---: |
| 各向同性，仅增大噪声 | 32 步 | 0/1024 |
| 各向同性，仅反向 | 6 步 | 1024/1024 |
| 沿原均值的秩一噪声，仅增大噪声 | 32 步 | 1024/1024 |
| 各向同性，反向且增大噪声 | 6 步 | 335/1024 |

表中噪声增大均指标准差变为原来的 4 倍。秩一场景中，每条流都至少有一次在旧动量仍获总体梯度非负支持时告警。两层 MLP 演示已验证单次反向传播能提取各样本沿旧动量方向的梯度投影。批内不确定性门控的检出能力、修正步对总体损失的影响，以及对旧任务的保持能力仍待验证。[中文研究报告](rco_gate_probe_v03/OptCL_Gate_Study_zh.md) · [逐场景指标](rco_gate_probe_v03/summary.csv) · [复现说明](rco_gate_probe_v03/README.md)

## v0.2 方法设计

每个参数块先计算当前梯度与上一步动量（经偏差校正）的内积，再与历史梯度之间的加权平均内积比较。历史平均排除了同一步梯度的自乘项，可以复用原动量、只用一个标量精确递推。在固定参数点且条件均值恒定时，即使噪声方差变化，两者之差的期望仍为零。当前实现另用两个标量估计波动尺度、累积告警证据。[数学推导](rco_noise_design/math_derivation.md) · [监测器实现](rco_noise_design/monitor.py)

优化器设计让普通步骤沿动量更新，触发时改用当前梯度。两种候选步都投影到同一历史代理预算和步长约束定义的可行域。一次干预只改变实际参数步，参考动量继续按固定系数更新。历史代理约束的是参数轨迹，能否改善旧任务表现需要单独测量。[完整设计，第 6 节](rco_noise_design/RCO_v02_Design_zh.md)

## 受控探针暴露了什么

以下取自单个 64 维块、信噪比为 1 的已有探针。每种场景各有 32 条评价流，另用 32 条流校准阈值。第二列衡量有用的及时告警，第三列衡量不必要的告警。两列使用各自研究问题对应的时间窗口。

| 动量系数 β | 均值反向后，在普通动量自然恢复前告警 | 均值不变、噪声标准差增至 4 倍后，前 32 步内误报 |
| --- | --- | --- |
| 0.9 | 30/32（自然恢复在第 7 步） | 12/32 |
| 0.99 | 32/32（自然恢复在第 69 步） | 27/32 |

旧尺度对方差跃升反应太慢，误报会集中在跃升后的短窗口。按整段数据统计每步误报率会掩盖这个问题。探针只观察动量，实际参数没有因告警而改变，因此这些数字衡量的是检测表现。[逐种子结果](rco_noise_design/results.json) · [探针代码](rco_noise_design/probe.py)

## v0.2 提出的问题与验证路线

1. **现有一次反向传播能提供多少区分能力？** 在保留固定参考动量和每块常数个标量的条件下，比较更及时的尺度估计与当前门控。如果单流证据不足，再判断独立微批确认能补充什么信息，并计入额外反向传播和临时梯度的成本。
2. **误报和延迟能否同时达标？** 新版本应分开使用新校准流和新保留评价流。预先约定方差突变后 32 步内至少一次误报的目标（草案为 ≤5%），报告事件数、总流数和区间，同时报告反向后在自然恢复前告警的比例，并把漏检计入结果。已有评价种子 200–231 已公开，不再用于挑阈值。
3. **及时告警能否变成学习收益？** 先在已知总体损失的变化二次目标上，固定历史代理，仅切换门控，测量实际执行步带来的损失变化。之后单独检验历史代理对遗忘的影响。进入多块网络前，还要测量在同一窗口内任意块误报的频率。

## 运行已有检查

在已安装项目依赖的 Python 环境中，从仓库根目录运行以下命令即可执行 7 项单元测试。原探针环境使用 NumPy 2.3.5。完整的依赖和探针复现命令见[组件说明](rco_noise_design/README.md)。

```bash
python -B -m unittest discover -s rco_noise_design -v
```

## v0.4 在变化二次目标上执行修正

在相同批次和历史预算下，比较保留动量、旧 RMS、方向 t 和批内方向 t。每场景 256 条配对流。各向同性反向时，批内门控使 32 步累计总体损失从 111.89 降至 106.92，但末步旧目标损失从 1.253 升至 1.321。秩一噪声单独扩大时，批内门控的累计损失为 22.98，方向 t 为 30.17，保留动量为 22.92。秩一且同时反向、扩噪时，批内门控相对保留动量的差值区间跨零。该解析实验不测神经网络运行速度或分类遗忘。[冻结协议](quadratic_v04/protocol.md) · [全场景与决策诊断](quadratic_v04/results.md) · [逐流结果](quadratic_v04/streams.csv)

## v0.5 三批确认的独立验证

在另一组每场景 256 条配对流上，三批确认将秩一反向的前六步检出从 41/256 提高到 75/256，相对单批门控的恢复期累计损失下降 0.226（配对 95% 区间为 −0.360 至 −0.092）。在秩一纯扩噪场景，事件后未触发。秩一且反向与扩噪同时发生时，三批方案在事件后的 32 步中也未触发，恢复损失与保留动量的差异区间跨零。各策略在事件前也独立运行，因此事件后零触发仍可继承不同的初始状态。在各向同性反向场景，三批方案改善新目标恢复，但最终旧目标损失高于保留动量。[冻结协议](quadratic_v05/protocol.md) · [完整结果](quadratic_v05/results.md)

两轮使用解析样本梯度，每个方法共享同样的采样预算。复现时在干净副本中进入相应目录，先将已发布的 streams.csv 移至其他位置，再依次运行 `python -B run.py` 与 `python -B summarize.py`。原始服务器环境使用 NumPy 1.26.4、SciPy 1.14.1 和单线程 BLAS。

## v0.7 兼容任务上的方向保护

两个随机旋转的回归任务有共同解。在 256 条新流上从同一已学旧任务状态分叉。所有方法都达到预定的新损失 0.10，此时动量、各向同性历史代理、三批完整修正的旧损失分别为 0.038216、0.038215、0.038216。Adam 为 0.019282，知道旧任务敏感轴的诊断对照约为 0.000001。三批完整修正在新阶段共触发 36 次。这一设置中，现有代理和门控对可避免旧损失的改善很小。旧任务只对一个方向敏感，此处的诊断对照使用了实际优化器无法获得的真实方向。[冻结协议](compatible_v07/protocol.md) · [全部结果](compatible_v07/results.md) · [逐流数据](compatible_v07/streams.csv)

## v0.8 在线估计一个历史方向

用一个与参数等长的向量从历史批梯度估计敏感方向，另一个向量保存动量。三种兼容回归条件各使用 256 条新流。所有方法均达到预定的新任务损失 0.10。全程在线训练时，旧任务只有一个敏感方向，估计器的匹配旧损失约 0.000001，普通动量为 0.038185。旧任务有两个敏感方向时，若新任务干扰估计器记住的方向，旧损失为 0.002198（动量 0.038186，Adam 0.026197）；达到新目标平均用 25.21 步（动量 15.73，Adam 2.03）。若干扰另一敏感方向，旧损失为 0.038189，与动量的 0.038198 接近。共同检查点对照也呈现相同趋势。方向覆盖和达到相同进度的代价都限制了这一机制。下一步重点是用相近字节预算表示多个敏感方向，并检验未覆盖方向与旧任务学习不足的影响。[冻结协议](direction_v08/protocol.md) · [配对结果](direction_v08/results.md)
