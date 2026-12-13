# 后续实验怎样与 FOGO 对照

[FOGO 修订版](https://arxiv.org/abs/2606.10406v2) · [作者公开实现](https://github.com/CruiseResearchGroup/FOGO/tree/59a769f53c781c7ce5351551b1a4e948f6ca1619) · [原版图像算法](../response_optimizer/algorithm_zh.md) · [固定输出空间下的更新器](../response_control/README.md)

**按类别顺序查看 Adam 的影响**　[三组双种子结果](orders_zh.md)列出全部四种优化器，并将曾提前查看的 4551 与后两个类序分开。[复算程序](paired_orders.py)核对原先披露的 96 个汇总数。原始训练头下的 DER++ 在三个类序中都是 Adam 第一，OptCL 分别落后 2.95、6.70 和 0.52 个百分点。换用共同统计读出，三个类序均为 OptCL 第一。

**把两方法起初都会的图片单独拿出来**　[旧图正确数的上下界](retention_zh.md)只使用已公开的起点与终点计数。无回放、共同统计读出下，在双方首次学完时均答对的旧图上，OptCL 的终点正确数在 12 个配对中分别至少比 Adam 多 1,451 张、比 FOGO 多 217 张。原始头与 DER++ 没有同样的保证。

## 论文先回答四个问题

1. **只换更新规则，模型能多记住多少，少学多少？** 固定基础模型、输出空间、训练顺序、损失、读出与回放，先看新旧任务完整矩阵。比较 OptCL、FOGO、Muon 与 Adam。候选一旦改用另一个分类器，就额外给所有方法相同分类器并列出原始输出。
2. **机制在哪一步起作用？** 从基础更新逐项加回模块，再从完整方法逐项移除。比较固定日程、步长匹配、没有历史项的对照。用同一实际提议的前后变化核对理论可观测量，单列代理改善却没有转化为真实保持的次数。
3. **换了模型和训练方式是否仍然成立？** 用同一个候选、相同的核心代码分别检验扩头分类、固定共享输出和语言模型低秩微调。图像原版和后续重构必须区分，不能用两个不同候选的最好结果拼成通用结论。
4. **代价是否合理？** 记录训练墙钟、共同读出时间、额外前向与反向、跨任务状态和训练峰值显存。给出总状态与仅优化器新增状态，注明回放内容和数值精度。资源先描述，不以运行慢为由筛掉某个对照。

## 与论文章节的对应关系

以下编号以 2026 年 11 月 27 日的第二版为准。较早版本中用户关注的表 3 对应这里的表 4。每行都说明能支持的主张和仍然缺少的证据。

|FOGO 的实验|原文识别条件|OptCL 的对应实验与边界|
|---|---|---|
|[图 2、表 3，稀有类别](https://arxiv.org/pdf/2606.10406v2#page=24)|CIFAR-10 中五类只保留一成，50 轮、十个种子。CIFAR-100 补充实验五个种子|只有在方法声称不依赖任务边界时，才计划使用无边界的同分布不平衡训练。当前两版均依赖训练边界，不能拿类增量成绩替代。|
|[表 1，PACS 跨域](https://arxiv.org/pdf/2606.10406v2#page=9)|四域共享七类，ImageNet ResNet-18，冻结 BN 运行统计，224 像素，15 轮，零回放和 ER|[两域开发](../pacs_gate_v16/protocol.md)与[已停止的方向保护方案](../pacs_directed_v88/report_zh.md)只作诊断。只有新的共享头候选得到开发证据才进入预定的独立两域确认，遵循原门槛保护四域测试集。|
|[表 4，PACS 组合](https://arxiv.org/pdf/2606.10406v2#page=27)|三个域序与两个种子，EWC 和 DER++ 内严格只换优化器。两种方法的配置见[附录 E](https://arxiv.org/pdf/2606.10406v2#page=24)|[v102 三方组合](../cifar100_combinations_v102/protocol.md)保留两组、三序、两种子的配对结构，但用 CIFAR-100 Class-IL。补充表报告实际分类头。若未来满足 PACS 原四域测试前提，保留[项目已预定的五种子](../pacs_gate_v16/protocol.md)，不追改为论文的两个。|
|[图 3、表 5，类序与划分](https://arxiv.org/pdf/2606.10406v2#page=28)|CIFAR-10，五个任务，原序与两种额外顺序，含不均匀任务。ResNet-18 从头训练，DER++，20 轮，五个种子|[v56](../cifar100_official_v56/protocol.md)用 CIFAR-100 十二个新序和一个固定序的六次重复。额外有三组全新类序的组合试验。均属项目配方，不能宣称已复现 CIFAR-10 的顺序实验。后续按下方代码口径单独锁定。|
|[表 6，十任务 Class-IL](https://arxiv.org/pdf/2606.10406v2#page=28)|CIFAR-100，十组十类，ResNet-18 从头训练，每组 50 轮，无增强，统一 DER++ 容量 500，五个种子|[v102](../cifar100_combinations_v102/protocol.md)的 DER++ 容量相同。预训练、输入大小、增强、学习轮次、训练 CE、旧行与读出不同。正式引用时只能用同协议实跑的对照。|
|[表 7，Task-IL](https://arxiv.org/pdf/2606.10406v2#page=29)|CIFAR-100，五层 AlexNet，十个任务头，评估时提供任务号，零回放，GPM 与二阶 FOGO 四种子|仅在该问题能区分新候选的更新机制时另开。当前只在正确组内重算的诊断不能当作这套训练结果。|
|[表 2、表 8，视觉问答与未见任务](https://arxiv.org/pdf/2606.10406v2#page=10)|LLaVA-1.5-7B、LoRA-MoE，十种问答类型，AP 和遗忘总和 SF。另看先学七种、未学三种的外推|尚无这项证据。预先固定未见任务集合和训练截止点，禁止事后选最好的未见任务。现有预算不自动扩展到大型多模态数据。|
|[表 9，持续指令微调](https://arxiv.org/pdf/2606.10406v2#page=30)|LLaMA-2-7B、LoRA-MoE，Super-NaturalInstructions 八任务、每任务五轮，ROUGE-L|[v104](../transfer_study_v104/protocol.md)先检验固定词表、同一个低秩适配器、真实语言输入，输出意图代号。只在此层成立才考虑自然语言生成的多任务证据。代号准确率不能与 ROUGE-L 横比。|
|[图 4，通用预训练](https://arxiv.org/pdf/2606.10406v2#page=10)|GPT-2 Small、约 492 亿 token，固定数据顺序、计算预算和学习率日程|与本项目当前的任务边界假设不匹配。没有证据支持通用预训练加速，不在现有资源中启动这一规模的工作。|
|[表 10–12、图 6–7，机制与容量](https://arxiv.org/pdf/2606.10406v2#page=30)|逐个加回、逐个删减、容量、训练曲线与低维近似保真度|利用锁定的 v56 完整轨迹分析固定日程、历史响应、写入和部署。[v104](../transfer_study_v104/protocol.md)保留量化、历史跨度、当前保护、等长径向对照。容量分析在候选通过后再做，同一预算下同时比较替代机制。|
|[表 13，效率](https://arxiv.org/pdf/2606.10406v2#page=35)|训练时间、峰值显存、跨任务状态|按同卡、同配对统计实际时间。原生分类头与共同统计读出两种口径并列。跨设备与并发情况只用于解释成本差异。|

## 必须分开记录的配方

- [官方 PACS 入口](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/domain_il_pacs/scripts/run_pacs.sh#L18-L32)的三个顺序和种子 0、1 与[数据定义](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/domain_il_pacs/task.py#L465-L476)相配。EWC 在线，系数 5000，每域 1024 样本。ER、DER++ 容量 100，批量 32。DER++ 的两个系数 0.1 和 0.5。原始 FOGO 根据是否 Sketch 开头和外部方法选择[不同配置](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/domain_il_pacs/fogo_config.py#L219-L262)。
- [CIFAR-10 论文附录](https://arxiv.org/pdf/2606.10406v2#page=24)写的 DER++ 回放批量为 32，两个系数为 0.1 和 0.5。[实际发布入口](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/class_il_cifar10/scripts/run_class_il.sh#L1-L28)和[配置](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/class_il_cifar10/config.py#L54-L64)采用 16、0.25、0.25，温度 2。若执行代码复现，将后者用于所有优化器。论文口径另立实验，禁止按成绩选择。[CIFAR-10 训练代码](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/class_il_cifar10/train.py#L369-L378)对模型输出直接计算 CE。不能把该实验和 PyCIL 式分段 CE 拼为一张无注释的胜负表。
- [PACS 的 AF](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/domain_il_pacs/train.py#L103-L131)对先前任务取平均，并会[在训练期间刷新历史峰值](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/domain_il_pacs/train.py#L563-L576)。[CIFAR-10 的 AF](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/class_il_cifar10/train.py#L91-L109)包含最后一项。v56、v102 和 v104 的主 AF 只对先前九组、按任务结束时测得的峰值计算。不同峰值观察频率、分母和 AP 权重均须标明，不能按缺失的逐轮分数反推。
- [官方仓库对应目录](https://github.com/CruiseResearchGroup/FOGO/tree/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning)的 CIFAR-100 是 Task-IL，不能把它当成表 6 的 Class-IL 脚本。论文参数不足以唯一确定的实现细节要单独披露。

## 本次可以从已有训练里回答的内容

[分析脚本](analyze.py)在正式结果揭晓前写定。它只读取已完成的全部 v56 轨迹，纳入 [v56 的执行记录](../cifar100_official_v56/execution_zh.md)。它不启动训练、不修改冻结检验、不产生新的确认性判据。表中顺序固定，任何负差均保留。

1. 对十二个新类序以及固定类序六个种子分别报告相同读出下的实测性能与计算成本，包含 Adam、Muon、FOGO、OptCL，冻结表征单列。再给出四方在每个阶段的 AP、AF 和新组学习能力。按[组合表追加 Adam](../cifar100_combinations_v103/report_zh.md)的需求，在 v56 开始后、全批结束与查看正式分数之前，追加相对 Adam 的同设备配对耗时、第一次学完与后续保持贡献。原清单已含 Adam，不追加训练或显著性检验。不会把不同任务或两个读出视为独立训练。
2. 固定类序拥有更完整的对照，从 Adam 加入分段回退、提议分数转移、逐轮日程、在线计算、临时部署，形成逐步对比。另在相同基础上比较标签转移、单比例、去掉旧响应、固定任一时间尺度和固定二者。只允许归因于相应对照改变的部分。新类序缺失的分支留空，不借用其他种子的数值。
3. 所有后续候选的开发与正式评价严格分离。先用可比的基础优化器、最有解释力的机制控制和每项训练所需的内存上界筛查。成功后锁定同一方法，在不同场景下只做接口适配。已有负结果保持原停止条件。新增存储合计严格低于 50 GB，单个实验保留首启 24 小时限制。没有显存、存储、时间或数据授权时，不用缩小的非等价测试替代大规模复现。

### 怎样读四方汇总表

在 v56 正式结果与 v103 组合结果各自复算完毕后，从仓库根目录运行 `python -B paper_evidence/combined.py`。脚本使用 ReportLab 和 Poppler，输出一页 PDF、PNG 和保留未舍入数值及样本标准差的 CSV。汇总表并排展示同一批训练模型的原始分类头及共同统计读出，并列出各任务首次学完均值、最终旧九组及末组的准确率。分别在每种训练设置的每一列里标出第一和第二名。

无额外持续学习损失的 Base 只取十二个新类序，EWC 与 DER++ 各自使用另外三个类序和每序两个种子。每一行仅对自身的配对训练求均值，两种读出是重复测量。不能跨设置相减来推断加入 EWC 或回放的效果。组合实验有一次经授权的中期查看，Adam 在这次查看之后另行预定和补跑。无回放主试验从开始就包括 Adam。
