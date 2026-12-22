# 复现说明

本目录用于[两个任务的短程配对](protocol_zh.md)。数据与权重按各自的原始使用条件取得。仓库只包含项目代码和计算结果。实验环境为 Python 3.12、PyTorch 2.7.1+cu128、Transformers 4.51.3、SentencePiece 0.2.1、Pillow 12.3、torchvision 0.22.1+cu128、NumPy 1.26.4 和 requests。保留完整参数精度设置和原始数据顺序。

## 复算已有结果

在此目录执行以下命令即可生成两臂得分、差值、同题得失和分阶段训练读数，不需要图像或 GPU。

~~~sh
python -B analyze.py
~~~

原始结果中 bits 是按固定评测顺序保存的二元正误记录，无题干、回答、原图或推理文本。paired_questions.csv 中左侧表示先运行的更新规则。统计每题两者都对、只左对、只右对和都错。生成前不向模型提供正确答案。由于评测图像可能有多道题，且只训练一个随机种子，不把逐题差异当成独立的训练重复。

[抽样核查](sample.py)基于标注产生 [匿名同图组号](results/sample.json)。训练两任务各有 2,048 张图，重叠 41 张。两个评测子集分别有 246 和 247 张不同图，共有 17 张图。训练与评测图像编号交集为零。主评分不变。另用[同图合并](precision.py)描述给定两次训练后，抽题可能造成的波动。令 $d_{ki}$ 为两臂在评测位置 $k$ 的同题命中差乘 100，$w_k$ 是对应指标的线性权重。每图残差 $r_g=\sum_k w_k\sum_{i\in g}(d_{ki}-\bar d_k)/n_k$，在涉及 $M$ 张不同图时报告 $\sqrt{M\sum_g r_g^2/(M-1)}$。识别题前后使用相同组号。该描述性标准误依赖图像间独立近似，没有估计训练种子变异。

## 训练所需的输入

1. [FOGO 作者实现](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/CLMoE/peft/tuners/fogo_optimizer.py)按固定提交放在 assets/ref.py。只依赖其优化器定义。主线从本仓库 matrix_evidence/optimizer.py 导入。原训练节点使用该文件的同版副本 kernel.py。
2. 使用原始 [CL4VQA 标注](https://drive.google.com/drive/folders/1mcAjzmCU1UVW0TKvsHAy9Sr1hmwsJudo)，按 plan.json 的文件名和公开文件 ID 放在 assets/qa。训练文件各包含 76,981 和 13,460 条图像对话，评测文件各包含 6,265 和 702 题。无需修改图像字段。图像来自 [COCO 2014](https://cocodataset.org/#download)。程序从 train2014.zip 和 val2014.zip 读取。warm.py 可从同一公共存储先取锁定子集的原图，以缩短归档下载等待。实验使用原公开训练集和评测集，按 stream.py 的顺序选择。
3. 将 [Vicuna v1.5 7B](https://huggingface.co/lmsys/vicuna-7b-v1.5)原始 Hugging Face 目录放在 assets，包含分片、索引和分词器。fetch.py 从对应 ModelScope 仓库分段下载到同一目录，并准备 COCO 归档。确认数据使用授权并检查磁盘后执行。视觉权重为 [CLIP ViT-L/14 336](https://huggingface.co/openai/clip-vit-large-patch14-336)，以 CLIP_DIR 指向已有本地目录。
4. start.sh 为训练服务器的入口，锁住一次试验并在物理 GPU 7 上顺序运行两个独立进程。其他机器需按本机环境调整挂载、PATH、共享视觉目录和 CUDA 可见卡号。study.py 使用环境变量 ROW 选择 plan.json 中的行号。两臂分开初始化，训练过程离线。每个阶段记录进度和汇总数字，不保存模型。单臂中断时，在同一时限内从初始种子开始重建该臂。各臂的 results/run-*.json 只有在计分完成后才原子写入。

## 与作者代码的对应和限制

- 模型与训练逻辑按 [任务一](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/scripts/LoraMoE/Train/1_recognition-TS.sh)和[任务二](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/scripts/LoraMoE/Train/2_location-TS.sh)重建。使用 SDPA、同一版本的 Vicuna 分词、回答和 EOS 位置交叉熵、96 组 MLP 路由器平均辅助项。仅在有监督的位置展开词表投影，避免为每个图像位置激活完整词表。采用单卡顺序累积、固定子集和批量贪心评测，与原作者完整训练时的数据覆盖、硬件并行和底层数值路径有别。
- 首次尝试中路由损失从非重入检查点外引用中间激活，首步反向时显存不足。改为将三个路由项与各层隐藏状态一起作为检查点输出。对小宽度、32 层、随机输入的 CPU 对照，未检查点化的完整词表损失与新计算得到的交叉熵、辅助项一致，864 份参数梯度和 1 份输入梯度的最大绝对差为零。这个本地 FP32 检查只核验反传路径，不证明与作者不同硬件训练逐位一致。
- 在当前短程中，每任务仅含两个 32 步窗口。单个专家最短边为 4，主线对它每侧至多保留一个历史方向。两个优化器的矩阵更新尺度含义不同。短程对照同时改变方向和幅值，不能分离两者的因果贡献。
