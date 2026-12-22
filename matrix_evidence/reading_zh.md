# 从 44 篇论文到可验证的优化器问题

[优化器接口](usage_zh.md) · [公式与适用范围](method_zh.md) · [实测与反例](README.md) · [同流差值](paired.csv)

这里把先前全文复核清单中的 26 篇 ICLR 2027 和 18 篇 NeurIPS 2026 论文，与开发过程中可以验证的问题逐项对应。A、B 延续原清单编号。左列链接会议页面或论文的 OpenReview 记录，中列写本项目的取舍或证据，右列给出可复查的实现或实验。跨任务、跨优化器的类比不代表复现了论文算法。这里只链接原文，未收录第三方全文。

## 四个会影响方法选择的问题

1. **准备保护什么。** A07、A08 与 B07 提供了不同的历史观测。用两个时段筛选时，单位总梯度二阶能量会重复强调高频变化，位移估计会遗漏方向反复抵消的变化。两者在十类同一开发序列上 AP 为 [40.58% 与 43.80%](../matrix_consensus_v248/report_zh.md)，还不能识别是哪一种误差导致差距。
2. **统计压缩后能对什么负责。** A10、B01、B06、B17 指向四个不同环节。固定秩保存、固定状态的精确解、数值求解和实际写回不能混成一个误差。[解集外界](../matrix_interval_v271/report_zh.md)控制住了最坏距离，却在后三组缩短了 98.78% 的矩阵步。[双半空间](../matrix_response_cone_v277/report_zh.md)还暴露出单行矩阵舍入造成的风险。
3. **旧组为什么失分。** A06、A14、A15、A16 与 B19 提示把时间和竞争对象同时拆开。十类外接 DER++ 的旧组在下一次切换就损失了大部分成绩。百类无回放的损失还在后续阶段累积。[按同组跟踪](transitions.csv)与[预测去向](destinations.csv)只使用已记录的汇总数，不在预测时提供组号。
4. **哪些参数需要不同的可行域。** A22、B05、B19 提示先识别初值结构和近似对称性，再选长度和方向。[逐行球](../matrix_row_dual_v276/report_zh.md)在两种预训练架构上都改善旧组，却让第一条卷积流的末组低 6.40 点。这个代价需要与 AP 一起报告。

## 研究方向与实验设计

| 论文 | 对优化器设计及证据的影响 | 核查 |
|---|---|---|
| A01 [FOGO](https://neurips.cc/virtual/2026/poster/152816 "FOGO: Forgetting-aware Orthogonalization Optimizer") · NeurIPS | 保留同一训练器和缓存配置做配对。独立报告首学、末组与 AF，开发差距不代表复现作者数值。 | [v220](../class_replay_pair_v220/report_zh.md) |
| A02 [SPIN](https://neurips.cc/virtual/2026/poster/149657 "From Generic to Dedicated: A Novel Optimizer for Online Continual Learning") · NeurIPS | 快慢参数会改变求梯度的位置。要始终在训练器可见的权重上反传，不从已有梯度推测另一个点。 | 设计边界 |
| A03 [STABLE](https://neurips.cc/virtual/2026/poster/154677 "STABLE: A Continual Learning Optimizer with Adaptive Drift Control") · NeurIPS | 检查当步半空间和阶段累计距离的差别。几乎每步碰到预算的椭球降低了首学。 | [v252](../matrix_radius_v252/report_zh.md) |
| A04 [OSD](https://openreview.net/forum?id=PoqSsLXms7&noteId=5GVN3q8feK "OSD: Orthogonal Spectral Descent For Continual Learning In Large Language Models") · ICLR | 区分双侧核心置零与仅一个方向内积为零。我们的解在旧方向上分级缩小，允许部分重叠。 | [v230](../matrix_split_v230/report_zh.md) |
| A05 [SPAR](https://openreview.net/forum?id=jJ7ZiV00I4&noteId=navydeZ417 "Rethinking Directional Constraints in Continual Learning through Spectral Capacity") · ICLR | 分离步长、进展和方向。匹配前两者后，剩余方向效应在两个种子上反转。 | [v243](../matrix_direction_v243/report_zh.md) |
| A06 [CTSC](https://openreview.net/forum?id=OiI5ZSYbnd&noteId=qc3pJWQ335 "CTSC: Cross-Task Score Calibration for Class-Incremental Learning") · ICLR | 用组内可判对与联合正确之差定位跨组损失，没有拟合校准器或读取标签改分。 | [错误去向](destinations.csv) |
| A07 [DiGPro](https://neurips.cc/virtual/2026/poster/154350 "Concentrated Gradients Amplify Forgetting: Dominant-direction Projection for Continual Multimodal Learning") · NeurIPS | 测试更新前单位总梯度的二阶能量。交错观测共同支持的方向未超过位移法。 | [v248](../matrix_consensus_v248/report_zh.md) |
| A08 [RG-LoRA](https://openreview.net/forum?id=jNvUbFifzw&noteId=R2NRe8SpTJ "RG-LoRA: Residual Geometry-Guided Continual Low-Rank Adaptation") · ICLR | 用双侧低秩因子概括参数变化，分别记录选中和合并后的能量。未保存低秩适配器或输入。 | [v230](../matrix_split_v230/report_zh.md) |
| A09 [双侧谱适配](https://openreview.net/forum?id=zZ34b2CDFC&noteId=yp59JVBLTG "Bilateral spectral Low-Rank Adaptation for Class-Incremental Learning") · ICLR | 重叠方向不能被两次独立扣除。用 Sylvester 解的交叉项恢复双侧区域的正确系数。 | [推导](method_zh.md) |
| A10 [SC-GPM](https://openreview.net/forum?id=hfwQ6I0yg4&noteId=hgFi3ui5FW "Scaling Gradient Projection for Continual Learning Over Long Task Sequences via Spectral Consolidation") · ICLR | 分开考察保留秩与保护强度。四倍历史容量也未超过原固定秩。 | [v237](../matrix_capacity_v237/report_zh.md) |
| A11 [固定秩与神经元再利用](https://openreview.net/forum?id=uXkO3yaysv&noteId=BW2AtcL50s "Why Subspace Protection Needs a Fixed Rank and Neuron Recycling in Task-Free Continual Learning") · ICLR | 保持固定存储并核对后期能否继续学习。没有使用激活缓存或重置单元。 | [v230](../matrix_split_v230/report_zh.md) |
| A12 [可塑性预测](https://neurips.cc/virtual/2026/poster/151631 "Predicting Plasticity in Deep Continual Learning: A Theoretical Perspective") · NeurIPS | 更强的当步预计下降没有带来更高终点准确率。合计下降量与新组首学必须分别报告。 | [v261](../matrix_progress_v261/report_zh.md) |
| A13 [谱惰性区间](https://openreview.net/forum?id=RkTzi4e9Jd&noteId=ZXMwt5zgtR "The Spectral Lazy Regime: Spectral Norms and Generalization in Continual Learning") · ICLR | 权重谱接近初始化与遗忘减少是两个命题。记录初始结构支持，不由结构推断泛化。 | [v236](../matrix_pool_v236/report_zh.md) |
| A14 [概念遗忘](https://neurips.cc/virtual/2026/poster/151099 "Lost or Hidden? A Concept-Level Forgetting in Supervised Continual Learning") · NeurIPS | 组内仍能判对说明读出竞争值得检查，无法证明单个概念或隐藏表征完整保留。 | [各时段](transitions.csv) |
| A15 [三种评估接口](https://neurips.cc/virtual/2026/poster/150119 "Revisiting Continual Learning in Language Models: A Three-Interface Diagnosis of Stability and Plasticity") · NeurIPS | 部署口径保留联合原始预测。组内诊断使用真组，只能作为误差分解。 | [预测数](counts.csv) |
| A16 [学习动力学](https://openreview.net/forum?id=1t9qqEazds&noteId=IXJcce3aej "Learning Dynamics of Continual Learning: A Unified View of Data Attribution, Forgetting, and Plasticity Loss") · ICLR | 对同一个旧组计算首次切换与后续净下降。两种训练流程的主要损失出现在不同时段。 | [逐组](transition_groups.csv) |
| A17 [几何冲突](https://neurips.cc/virtual/2026/poster/155126 "Geometry Conflict: Explaining and Controlling Forgetting in LLM Continual Post-Training") · NeurIPS | 同等长度的增量会与入口状态产生不同交叉项。用累计响应约束验证，记录未通过的误差证书。 | [v277](../matrix_response_cone_v277/report_zh.md) |
| A18 [FS-EWC](https://openreview.net/forum?id=gejL7zYGCR&noteId=AAMzJhR1WY "Beyond Parameter Protection: Fisher-Shaped EWC for Replay-Free Continual Learning") · ICLR | 历史子空间不能直接充当旧损失曲率。用两个时段的梯度差形成割线，首学提高 0.86 点，旧组低 0.60 点。 | [v315](../matrix_paired_secant_v315/report_zh.md) · [推导](method_zh.md) |
| A19 [Gram-Skewon](https://openreview.net/forum?id=yuA7HsZIhg&noteId=x4nQExZOUU "Preserving Plasticity in Continual Robot Learning from Pixels with Stiefel-Constrained Optimization") · ICLR | 检验中心化 Gram 集中度。十类两颗种子相对双侧原步均提高。对同角度替代方向，AP 差为 −1.48 和 +0.12 点。固定七类跨域未复现。 | [v307](../matrix_turn_repeat_v307/report_zh.md) · [v274](../matrix_contrast_gram_v274/report_zh.md) · [v294](../matrix_contrast_repeat_v294/report_zh.md) · [v295](../matrix_gram_domains_v295/report_zh.md) |
| A20 [GS-Muon](https://openreview.net/forum?id=APkYU4FkeR&noteId=BHsBZEAyAi "Geometric-Steering Muon for Online Large Language Model Fine-Tuning") · ICLR | 方向修正与谱变换顺序可能改变梯度对齐。沿等长度、等下降量的可行方向检查最坏距离。 | [v266](../matrix_minimax_v266/report_zh.md) |
| A21 [MT-CC](https://neurips.cc/virtual/2026/poster/148768 "MT-CC: Multi-Group Temperature Scaling for Asymmetric Calibration Behavior in Class-Incremental Learning") · NeurIPS | 同时看末组命中、同组分类错误和旧图误入。预测向某组集中无法判定概率校准。 | [错误去向](destinations.csv) |
| A22 [预训练与微调一致性](https://openreview.net/forum?id=JvCVetwXW7&noteId=rulD1piMHE "Optimizer-Model Consistency: Full Finetuning with the Same Optimizer as Pretraining Forgets Less") · ICLR | 按初始谱和四阶矩判断已有结构，未读取预训练优化器状态。比较从头与预训练流程时保留混杂因素。 | [v265](../matrix_transfer_context_v265/report_zh.md) |

## 机器学习算法与应用数学

| 论文 | 对优化器设计及证据的影响 | 核查 |
|---|---|---|
| B01 [受约束谱预条件](https://neurips.cc/virtual/2026/poster/149304 "Constrained Stochastic Spectral Preconditioning Converges for Nonconvex Objectives") · NeurIPS | 把谱提议与近端历史代价分开，在同样的两个目标上比较加和与[控制较大项](../matrix_epigraph_v312/protocol_zh.md)。 | [推导](method_zh.md) |
| B02 [Schatten 几何](https://neurips.cc/virtual/2026/poster/148891 "From SGD to Muon: Adaptive Optimization via Schatten-p Norms") · NeurIPS | 检查奇异值响应与整体步幅。四次多项式压平谱，不能直接套用固定阶范数的最优性。 | [v230](../matrix_split_v230/report_zh.md) |
| B03 [QSD](https://openreview.net/forum?id=qGRoonNqya&noteId=zKeA6GxPdE "Beyond the Matrix Sign: Quadratic Spectral Descent") · ICLR | 二次度量能同时更改方向和尺度。固定半径的二阶修正对两种模型作用不同。 | [v260](../matrix_dual_geometry_v260/report_zh.md) |
| B04 [谱替换](https://openreview.net/forum?id=708MZ9pBGw&noteId=mmFIxyt7do "Muon is Not That Special: Random or Inverted Spectra Work Just as Well") · ICLR | 同状态中同时匹配步长和一阶下降。单独匹配长度不足以区分下降量的效应。 | [v243](../matrix_direction_v243/report_zh.md) |
| B05 [MuonIO](https://openreview.net/forum?id=BXspVzrR8s&noteId=4xEhTm5OFk "MuonIO: Principled Norm-Aware Descent for Embedding Tables and Language Model Heads") · ICLR | 用逐行球限制最坏单行响应，核对中心化约束下的原始对偶间隙。首条流的等长对照未复制收益。[交叉复核](../matrix_row_cross_v288/report_zh.md)中，两种架构遗忘的变化方向相反。 | [v276](../matrix_row_dual_v276/report_zh.md) · [v291](../matrix_row_length_v291/report_zh.md) |
| B06 [LOCU](https://neurips.cc/virtual/2026/poster/155725 "LOCU: Löwdin-Orthogonalized Constraint Updates for Multi-Constraint Policy Optimization") · NeurIPS | 小对偶系统要处理法向共线和活动集切换。双半空间的实际写回有六条记录未达数值阈值。 | [v277](../matrix_response_cone_v277/report_zh.md) |
| B07 [高秩更新的流式 PCA](https://openreview.net/forum?id=bQqcOEDj7K&noteId=4vOdzXtOts "Gap-Free Streaming PCA Beyond Rank-One Updates: Near-Optimal Rates and Applications to Differential Privacy") · ICLR | 用小矩阵更新历史因子，梯度二阶量与位移的截断误差分开核查。 | [v248](../matrix_consensus_v248/report_zh.md) |
| B08 [谱归一化与凸几何](https://openreview.net/forum?id=KQLAemmixL&noteId=KpstHSW2Y2 "When Does Adaptive Spectral Normalization Define a Fixed Convex Geometry?") · ICLR | 每一步固定状态的凸解不足以推出整个自适应更新场来自同一势函数。 | [推导](method_zh.md) |
| B09 [Schatten 阶选择](https://openreview.net/forum?id=PoEFQaSxta&noteId=WoyDsDh6tO "When to use what Schatten-p norm in deep learning?") · ICLR | 固定批量与裁剪，比较逐行球、谱上界与含 Schatten 四次正则的约束。更平的谱没有带来一致改善。 | [v285](../matrix_frame_v285/report_zh.md) · [v293](../matrix_row_coupling_v293/report_zh.md) |
| B10 [非欧信赖域](https://neurips.cc/virtual/2026/poster/151473 "Understanding Gradient Orthogonalization for Deep Learning via Non-Euclidean Trust-Region Optimization") · NeurIPS | 以历史二次型定义预算。在同能量下增加当前进展，旧四组损失反而加重。 | [v261](../matrix_progress_v261/report_zh.md) |
| B11 [Soren](https://openreview.net/forum?id=rseM9HVC7i&noteId=2tQIQjhuMg "Orthogonal Witness Control for Muon Optimization via Sigmoid Spectral Reshaping") · ICLR | 连续重塑谱和精确极因子有不同误差。明确有限次谱变换，不能将归一后的步当作精确矩阵符号。 | [推导](method_zh.md) |
| B12 [长时域目标](https://openreview.net/forum?id=j7OOgZTIUj&noteId=YBYMupwQzt "Long-Horizon Meta-Objectives Induce Spectral Flattening") · ICLR | 验证时固定相同旧组从首学跟踪至终点，不以单步内积代替多步训练效果。 | [各时段](transitions.csv) |
| B13 [动量的谱滤波](https://neurips.cc/virtual/2026/poster/155576 "Denoise First, Orthogonalize Later: Understanding Momentum in Muon via Spectral Filtering") · NeurIPS | 先平均再做谱变换。动量能量调幅改善了首学，但增加了跨组失分。 | [v241](../matrix_velocity_v241/report_zh.md) |
| B14 [子空间优化与残差](https://openreview.net/forum?id=bRR01VwZel&noteId=QKDoZqkWRh "Memory-Efficient Subspace Optimization with Residual Correction: From Momentum SGD to Muon") · ICLR | 更新基时只合并历史因子。阶段内动量随边界释放，未把旧坐标直接搬到新基。 | [实现](optimizer.py) |
| B15 [谱消去](https://openreview.net/forum?id=8fIztG0abX&noteId=89x1qxVjcZ "Spectral Deflation for Factorization-Free Matrix Filtering in Muon and Semidefinite Programming") · ICLR | 短迭代可能误判弱谱，用原始与对偶间隙及独立稠密解核对关键子问题。 | [v276](../matrix_row_dual_v276/report_zh.md) |
| B16 [有预算的方向记忆](https://openreview.net/forum?id=X2cuvFmdQ5&noteId=Q0D0KcKl2c "Beyond the Merged Vector: Fixed-Budget Directional Memory for Data-Free Continual Model Merging") · ICLR | 检查固定秩下多个阶段的方向丢失。单独增加容量不保证更高 AP。 | [v237](../matrix_capacity_v237/report_zh.md) |
| B17 [有记忆的约束在线优化](https://neurips.cc/virtual/2026/poster/154422 "Dynamic Optimistic Constrained OCO with Memory via Delay Equivalence") · NeurIPS | 只用写回位移更新交错运动。实际舍入、局部求解和截断界分别报告。 | [v271](../matrix_interval_v271/report_zh.md) |
| B18 [SP-CL](https://openreview.net/forum?id=R8a5AIvqQ1&noteId=6Dodq5DBqT "Score-Preserving Continual Lasso under Task Shift") · ICLR | 平方损失的充分统计启发对历史信息的检查。坐标累计功的代价虽然下降，第二组首学仍低了 19 点，无法据此重建旧风险。 | [推导](method_zh.md) · [v302](../matrix_credit_v302/report_zh.md) |
| B19 [分组交叉熵的结构偏置](https://neurips.cc/virtual/2026/poster/148482 "The Structural Bias of ℓ₂-Regularized Cross-Entropy Heads in Class-Incremental Learning: Characterization, Limits, and a Gauge-Anchoring Fix") · NeurIPS | 联合梯度公共步在百类损失旧组。[仅在收尾时分离两个方向](../matrix_boundary_moment_v314/report_zh.md)改善了 Transformer，卷积网络未通过。十类联合训练不满足分块假设，[第二阶段后](../matrix_response_sphere_v300/report_zh.md)矩阵的行和能量已超过预设上限。 | [v235](../matrix_symmetry_v235/report_zh.md) · [v299](../matrix_joint_direction_v299/report_zh.md) · [v289](../matrix_contrast_support_v289/report_zh.md) |
| B20 [流式子空间的不确定性](https://neurips.cc/virtual/2026/poster/155197 "Inference and Uncertainty Quantification for Streaming r-PCA") · NeurIPS | 分时段检验同一方向的运动，登记遗漏方向。两个时段来自同一轨迹，不能据此构造独立置信区间。 | [v230](../matrix_split_v230/report_zh.md) |
| B21 [矩阵动量与归一化](https://openreview.net/forum?id=Rzb1DDbMI3&noteId=QsDjGwQ7Zc "Normalization Rigidity and Recovery in Matrix Momentum") · ICLR | 逐次核查实际步与当前总梯度的内积。单批的符号不能代替平均梯度的期望。 | [v271](../matrix_interval_v271/report_zh.md) |
| B22 [凸 Lipschitz 反例](https://neurips.cc/virtual/2026/poster/155248 "Muon Does Not Converge on Convex Lipschitz Functions") · NeurIPS | 保留退化、未收敛和未过数值要求的案例。局部解有界不足以推出训练整体收敛。 | [v277](../matrix_response_cone_v277/report_zh.md) |
