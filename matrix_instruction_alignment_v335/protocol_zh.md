# 视觉投影起点与 7B 短程学习

## 疑问与范围

[v331](../matrix_instruction_pair_v331/protocol_zh.md) 首任务两臂分差很大，且其中一臂几乎没得分。此时尚无旧任务，不能以历史约束解释。这里检验 64 步短程结果对**视觉投影初值**的依赖。方案在看过 v331 的首学结果后制定，属于事后提出的机制检查。训练前锁定本文件和 [plan.json](plan.json)，不会因为下述零步检查或测试分数切换设置。

[FOGO 首任务脚本](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/scripts/LoraMoE/Train/1_recognition-TS.sh)指向 Vicuna，没有传入 pretrain_mm_mlp_adapter。[原始 CL-MoE 指南](https://github.com/ECNU-ICALK/CL-MoE#instruction-tuning)和[第一阶段训练脚本](https://github.com/ECNU-ICALK/CL-MoE/blob/a9eff1c35a0cea13aa48e7233f5bbc8dd7b09471/scripts/CLMoE/Train_MOE/1_recognition.sh)要求设置该参数。这里只借用投影初值，秩、缩放系数与优化器仍按 FOGO 侧设置。[LLaVA 模型表](https://github.com/haotian-liu/LLaVA/blob/main/docs/MODEL_ZOO.md)列出与 Vicuna-7B-v1.5、CLIP-L-336 和两层 GELU 匹配的 LCS-558K 预训练投影。这里把这个初值作为单独的对照。资料不足以确认 FOGO 论文实际使用了哪种初始化。保留 v331 的随机初值记录和结论范围，绝不追改。未使用完整的 LLaVA 对话微调权重，因为[微调配方](https://arxiv.org/pdf/2310.03744#page=9)已包含 VQAv2。

## 协议

1. 数据、抽样、划分、模型、批次、优化器、训练器与 v331 完全复用。CL4VQA recognition、location 各 2,048 条训练对话，每任务 64 次更新，批量 32，seed 42，各用原先固定的 256 道测试题。按 v331 固定名义幅值对比作者 FOGOForHF 和本项目固定 A，参见[复现说明](../matrix_instruction_pair_v331/reproduce_zh.md)。实际训练之前以严格键匹配载入四个投影张量，其他可训练参数初始化保持不变，投影依然参与训练。优化器只接收参数和总梯度。第二阶段无回放。
2. 先执行 FOGO 再执行 A。首臂的初始模型在载入前与载入后各做一次零步诊断，测试识别和位置，每项 256 题，贪心最多 64 个新词元，报告触顶数。生成时关闭 dropout，两轮检查恢复随机数流。零步诊断用于刻画初值能否直接输出短答案。它不独立证明后续视觉学习效果。
3. 每臂按 v331 在识别学完后评识别，位置学完后评识别和位置，贪心最多 1,024 个新词元，忽略大小写精确匹配。保留正确率、逐题正误、输出长度、空回答数、不同回答数、最频繁回答占比及训练损失，不落盘题干、回答、图像、模型或特征。
4. 每次正式评测后，在前 128 题内把图像按首个可行正循环平移量重新配给问题，保证每题与其真图不同，问题、答案与图像边际分布不变。报告同一 128 题真图准确率减错图准确率、配对得失与输出改变比例。这个诊断衡量模型是否利用了图像和问题的对应关系。配错图片仍可能给出同样答案，结果不代表纯视觉贡献。错图分数不用来训练、选模或改变主评分。
5. 主分析比较两种初值下每臂的识别首学、旧任务终测、新任务终测、两任务最终均值、平均首学和旧任务净下降。列出初值引起的各臂改变量、两臂差距的变化及同图合并的描述性标准误。识别首学和后两项均低时，低遗忘无判别力。两臂初始交叉熵应一致。另报告两组训练矩阵的实际运动量。仅有一颗种子，且这两个任务的顺序固定，不能推断完整十任务表现或其他种子的误差。

## 执行边界

复用前一轮只读 assets、CLIP_DIR 和运行环境，新增 [LCS-558K 投影](https://huggingface.co/liuhaotian/llava-v1.5-mlp2x-336px-pretrain-vicuna-7b-v1.5/resolve/5414da88308e4287a29f2e9609256458afb0a981/mm_projector.bin) 放在本目录 assets/model.bin。只以 weights_only 模式在 CPU 读取。当前目录运行 study.py，ROW 取 0 或 1。start.sh 和 guard.py 是物理 GPU 7 的顺序启动与时间、存储保护。新目录从零开始，投影占 41,961,085 字节，预计含记录共 150 MB，1 GB 之前停止新增写入，重试与两臂共用 60,300 秒上限。输入缺失、形状不符、非有限值或资源不足先停止查因。支持在同一时钟内复用已完成臂的独立记录。测试集不作为搜索、停训或更换主线的依据。
