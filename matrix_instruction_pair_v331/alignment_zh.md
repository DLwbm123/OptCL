# 低分核查与复现边界

首任务识别，FOGO 只答对了 1/256，A 为 43/256。此时没有跨任务记忆生效。这个差距首先是新任务学习问题。无论后续任务多少，都不能事先断言按当前每任务 64 步的训练量会追上论文。相反，这个结果也不足以否定作者按完整训练量报告的数值。

## 训练量和学习率进度

[作者入口](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/scripts/LoraMoE/Train/Train.sh)按顺序执行十个任务。[首任务](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/scripts/LoraMoE/Train/1_recognition-TS.sh)按训练集走一遍，两个进程各取 16 条。下表按本地公开标注数、有效批量 32 和末批补齐计算。对话条数与多轮对话内的回答数分开列出。

|任务|训练对话总数|本次对话|本次监督回答|覆盖|一轮预计步数|一轮预热步数|本次步数 / 预热|
|---|---:|---:|---:|---:|---:|---:|---:|
|识别|76,981|2,048|3,981|2.66%|2,406|73|64 / 2|
|位置|13,460|2,048|2,246|15.22%|421|13|64 / 2|

短程按 64 步重新安排预热与余弦衰减。完整识别训练的第 64 步仍在预热，短程已接近零学习率，两者的检查点含义不同。按 $w=\lceil0.03N\rceil$、$j=0,\ldots,N-1$ 的更新倍率

$$
h_j=\begin{cases}
j/w,&j<w,\\
[1+\cos(\pi(j-w)/(N-w))]/2,&j\ge w
\end{cases}
$$

有 $\sum_j h_j=N/2$，因为两个区间各自的端点偏差抵消。64 步的名义倍率和是 32，完整识别约为 1,203，位置约为 210.5。实际训练的首步倍率是 0。名义倍率和不能直接换成准确率或参数净位移。

## 如只增加任务数

按[论文表 2](https://arxiv.org/pdf/2606.10406v2#page=10)，FOGO 后八项合计 525.68，平均 65.71%。固定 A 在第二任务之后识别和位置得分为 $49/256$ 和 $72/256$。如果这两项到十任务结束时都不再改变，即便后八项达到论文同一均值，总 AP 也只有 $(100(49+72)/256+525.68)/10=57.29$%。若目标为 62.50%，后八项需平均 72.22%。这是条件计算，未计入后续学习对前两项的正迁移或遗忘，也没有把子集成绩看作全量估计。

## 起点和适配器

|项目|公开信息|本次处理及其影响|
|---|---|---|
|视觉起点|[论文附录 E.3](https://arxiv.org/pdf/2606.10406v2#page=25)描述 LLaVA-1.5-7B。FOGO 首任务脚本的模型路径是 Vicuna。其[训练参数](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/llava/train/train_MOE.py#L65-L73)将外部投影默认为空，[视觉模块](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/llava/model/llava_arch.py#L65-L87)在没有已有投影时新建投影。|使用公开 Vicuna、冻结 CLIP 和随机初始化的两层 GELU 投影，投影随任务训练。不能据此断言论文实际运行时的本地权重路径和内容。|
|原基准初值|[CL-MoE 首任务命令](https://github.com/ECNU-ICALK/CL-MoE/blob/a9eff1c35a0cea13aa48e7233f5bbc8dd7b09471/scripts/CLMoE/Train_MOE/1_recognition.sh)明确使用 [LCS-558K 预训练投影](https://huggingface.co/liuhaotian/llava-v1.5-mlp2x-336px-pretrain-vicuna-7b-v1.5)。|此项值得单独比较。直接换整套对话微调后的权重还会改变语言模型，[其训练数据含 VQAv2](https://arxiv.org/pdf/2310.03744#page=9)。|
|单专家秩|附录 E.3 举例为 $11008\times16$ 与 $16\times4096$。[实际导入](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/CLMoE/peft/tuners/__init__.py#L27-L29)的 [loramoe.py](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/CLMoE/peft/tuners/loramoe.py#L94-L150)将传入的总秩除以专家数。|总秩 16，4 个专家，每个秩 4。实际包含 23,199,744 个因子参数、2,457,600 个路由参数和 20,979,712 个投影参数，共 46,637,056 个。若只把每个专家改成秩 16，总数会变为 116,236,288。这是假设的结构变化。|
|评测|[作者推理](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/llava/eval/CLMoE/eval_token_monitor.py#L59-L130)使用 Vicuna v1、原图 CLIP 处理、贪心解码。[评分脚本](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/llava/eval/CLMoE/eval_vqav2.py#L15-L29)逐题忽略大小写作精确匹配。|采用相同提示及判分，推理为 BF16、左补齐批量 8。原代码按题生成，使用半精度。未验证输出逐词相同。测试前向不输入答案。|

## 7B 公开优化器与论文公式

这里用的是作者发布的 7B 优化器版本。双动量、5 步和 4 步 Newton–Schulz、宽边投影、短期滤波、长期冻结方向校正、近端回升和 RMS 归一化均能在[实现](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/CLMoE/peft/tuners/fogo_optimizer.py#L794-L885)中找到。下面区分三处对数值或算法有影响的细节。

**慢快方向融合。** [附录 D.1](https://arxiv.org/pdf/2606.10406v2#page=21)用固定插值系数 $\xi=0.25$，把慢方向朝快方向旋转 $\xi\theta$。[发布函数](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/CLMoE/peft/tuners/fogo_optimizer.py#L237-L247)先按两方向的余弦相似度改变系数，忽略数值保护时为 $\operatorname{clip}(\xi(1+\cos\theta),0,1)$。两方向越接近，快方向所占比例越大。夹角钝时，转向快方向的比例更小。另有近共线保护。这里的角度是投影空间中融合前后方向的夹角，后续还有滤波和近端回升。

|慢快夹角|论文名义转角|调用作者函数的实测转角|
|---:|---:|---:|
|30°|7.5°|14.00°|
|60°|15°|22.50°|
|90°|22.5°|22.50°|
|120°|30°|15.00°|
|150°|37.5°|5.02°|

[复算程序](blend.py)在 CPU 上构造两个单位向量，直接调用本轮导入的函数，[实测值和冻结配额](results/blend.json)可直接检查。该差异从第一任务开始即可改变更新。测试没有衡量它在 7B 中具体影响了多少分。

**冻结配额。** [附录 E.3 第 26 页](https://arxiv.org/pdf/2606.10406v2#page=26)对九个 LoRA 码本写的是每个冻结 23 个，逐字理解对应 207 个。[仓库说明](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/README.md#L435-L442)与[默认配额](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/CLMoE/peft/tuners/fogo_optimizer.py#L354-L385)一致，九个码本**合计** 23 个，按深度分为 6、7、10。投影另有一个码本并冻结 3 个。第一阶段日志共 26 个，符合代码。这个差别到第二个任务才会影响参数更新，不能解释首任务得分低。

**数值保护。** [第 4.3 节](https://arxiv.org/html/2606.10406v2#S4.SS3)把最终方向的范数分母写成 $\|\hat O\|_F+10^{-8}$。[7B 默认参数](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/CLMoE/peft/tuners/fogo_optimizer.py#L426-L431)和[实际缩放](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/CLMoE/peft/tuners/fogo_optimizer.py#L985-L993)用的是 $\max(\|\hat O\|_F,10^{-6})$。正常量级下影响很小，近零方向有区别。

以上说明公开实现与公式有可定位的细节差异。缺少论文运行时的完整配置和日志，无法判定表 2 的确切版本或据此推断分差成因。

## 低分之后的检查

[A 与 FOGO 共用的输入路径和优化器检查](audit.py)可在 v331 对应环境运行，设置 CLIP_DIR 后执行 `python -B audit.py`，见[汇总](results/audit.json)。

- 逐条解码两个子集的监督区。6,227 个回答与标注一致，结束符也是 6,227 个，全部图像位置忽略损失。训练无整条忽略或触及长度上限。每个测试子集的 256 个问题编号均唯一，答案没有空值或首尾空白，生成前均以助理提示结束。
- 按真实形状、模块名称和学习率分组，向作者 FOGOForHF 输入合成梯度，在满倍率下做一个独立更新。用的是默认 $\sigma=0.2$，最短边下限为 4。864 个适配器和路由矩阵、两个投影矩阵均走矩阵分支。仅两个偏置走 AdamW。得到十个码本。真实训练在第一任务冻结 26 个中心。合成检查验证的是分组与步长量纲，无法恢复原训练中的逐步梯度。
- 在非退化方向上，作者[矩阵归一化](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/CLMoE/peft/tuners/fogo_optimizer.py#L985-L993)把每步每元素 RMS 设为 $\sigma\eta h_j$。合成步实测适配器和投影均值约为 $4\times10^{-5}$ 和 $4\times10^{-6}$。A 对应名义值是 $3.5\times10^{-4}$ 与 $3.5\times10^{-5}$。两组名义尺度相差 8.75 倍。A 的极分解近似和历史约束、两者的零梯度、方向相消等都会影响实际位移。
- 本轮仅保存数值和逐题正确位。不能从这些记录还原原始生成文本，也无法事后断言低分究竟源于同一短答重复、格式不符还是视觉识别错误。因此后续单独记录空输出数、众数频次等聚合量，增加保持问题不变的错图评测。

这些检查缩小了排查范围，仍不能把差距全部归因于其中某一项。短程结果首先用于比较给定训练预算下的行为。要检验抗遗忘，应同时观察有可比首学水平的旧任务保留和新任务获取。
