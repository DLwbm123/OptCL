# FOGO 的 Transformer 实验证据

核对 [FOGO 第 2 版](https://arxiv.org/abs/2606.10406v2) 和[作者公开仓库的固定修订](https://github.com/CruiseResearchGroup/FOGO/tree/59a769f53c781c7ce5351551b1a4e948f6ca1619)。下面的数字均为 FOGO 论文报告，不是本项目复现。按训练主干和任务区分，共三类训练，另有一个未见任务评测。

|实验和原始位置|实际更新的参数|训练和评估|FOGO 与对照|
|---|---|---|---|
|[§5.3 表 2](https://arxiv.org/html/2606.10406v2#S5.SS3) · [附录 E.3](https://arxiv.org/html/2606.10406v2#A5.SS3)|LLaVA-1.5-7B 语言侧 MLP 的 gate、up、down 上加 4 个 LoRA 专家，秩 16。CLIP ViT-L/14@336 冻结|VQA v2 连续 10 种问题类型，每任务 1 轮，批量 32，学习率 2e-4，3% 预热及余弦衰减。每任务结束使用真实边界固化码本|AP / 遗忘总和 SF 分别为 FOGO 62.50 / 7.14、AdamW 60.68 / 18.12、Muon 60.86 / 17.39|
|[附录 F.3 表 8](https://arxiv.org/html/2606.10406v2#A6.SS3)|相同 LLaVA 和 LoRA-MoE 设置|只训练前七项，直接评测未训练的类型、子类别和因果推理|FOGO 的三项分数为 59.95、60.47、29.88，分别比 Muon 高 2.15、2.12、0.85。这是未见类型迁移，不能当作已学知识保持|
|[附录 F.4 表 9](https://arxiv.org/html/2606.10406v2#A6.SS4)|冻结 LLaMA-2-7B，注意力及 MLP 投影使用 8 个专家，秩 4|Super-NaturalInstructions。按 1572、363、1290、181、002、1510、639、1729 连学八项，各 5 轮。最后统一复测 ROUGE-L|AP / AF 分别为 FOGO 50.42 / 3.89、AdamW 47.05 / 5.24、Muon 48.60 / 6.12。另有 O-LoRA 50.10 / 1.23 和 InfLoRA 47.32 / 1.81。最高均分和最低遗忘由不同方法取得|
|[§5.4 图 4](https://arxiv.org/html/2606.10406v2#S5.SS4) · [附录 E.4](https://arxiv.org/html/2606.10406v2#A5.SS4)|GPT-2 Small，约 125M，从头预训练。FOGO 施加在 Transformer 块内矩阵，其他参数由 Adam 系列更新，长期保护关闭|OpenWebText，RoPE，长度 1024，共 100,000 步、约 492 亿 token，学习率 6e-4，预热 2,000 步|训练和验证损失为主。FOGO 在前约 30,000 步收敛较快，最终损失相近。论文没有以此检验任务间遗忘|

## 容易混淆的地方

- [视觉持续学习](https://arxiv.org/html/2606.10406v2#S5.SS2)在 PACS、CIFAR-10 和 CIFAR-100 的视觉主实验使用 ResNet-18 或 AlexNet。[代码的训练入口](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/domain_il_pacs/train.py#L230-L240)虽然能构造 CIFAR-100 的 TinyViT，论文中没有报告单独训练 ViT 或 DeiT 的对应主表。LLaVA 视觉塔冻结，也不提供这项验证。
- [表 13](https://arxiv.org/html/2606.10406v2#A7.SS6)列出的 FOGO 墙钟是双卡 VQA 857.4 分钟、四卡 GPT-2 964 分钟。不能直接当成本项目共享单卡估时。GPT-2 附录把 60 写成有效批量。[作者说明](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/README.md#L408-L416)和[配置](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/gpt2_pretraining/config/small_fogo.py)对应每卡 60、累积 2、4 卡，即全局每步 480 条，得到 49.152B token。
- 作者公开了 [LLaVA 任务脚本](https://github.com/CruiseResearchGroup/FOGO/tree/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava) 和 [GPT-2 脚本](https://github.com/CruiseResearchGroup/FOGO/tree/59a769f53c781c7ce5351551b1a4e948f6ca1619/gpt2_pretraining)。核对时未定位到表 9 对应的独立执行入口，不能默认拥有其样本划分、路由或解码细节。附录未写明表 9 的全部边界调用，不能用表 2 的细节替代。
- [图 6](https://arxiv.org/html/2606.10406v2#A7.SS3)、[图 8](https://arxiv.org/html/2606.10406v2#A7.SS7)和[附录 H](https://arxiv.org/html/2606.10406v2#A8)另报训练损失、专家表示和个例，不属于新数据集上的独立任务。

## 对冻结方法的启示

[本项目 96 像素开发流](../matrix_pair_v377/report_zh.md)中，DeiT-Tiny 的 ResponseAdam、Adam 和 FOGO 的 AP 分别为 77.71、75.67、66.74。前两者相差 2.04 点，远小于本地 FOGO 的差距。正式判断应优先看同学习率连续 Adam 和同样不接收边界的外部方法。全参数的 PACS 224 DeiT-Tiny 可以检查增益能否跨分辨率保留，须标为项目扩展。语言侧若希望直接检验跨任务保持，表 9 比单任务预训练更贴近研究问题。秩 4 或 16 的 LoRA-B 只有少数输入列，对右侧最多 32 秩的优化器要额外区分方向选择和响应收缩。

新登记的 [Qwen2.5-7B 八任务](../matrix_text_v388/protocol_zh.md)只沿用表 9 的任务顺序、轮数和适配设置，三种优化器均重新训练。原始 LLaMA-2 基座和十项 VQA 训练继续暂停。早期短程结果来自旧优化器，不能填入冻结 ResponseAdam 的行。
