# 复算结果与全新训练

## 只复算已公开的数据

在本目录按顺序运行下列脚本。Python 3.11 或以上版本即可，无需图像与 GPU。

```bash
python3 -B analyze.py
python3 -B plot.py
```

- [统计程序](analyze.py)读取并验证本轮 24 条 `results/run-*.json`。每条流有十个已见域的阶段末测试计数。它还核验上一轮 [PACS 的原始启动条件](../matrix_alignment_v379/check.py)。
- 这份归档的第 1 号计分文件严格保留最初训练的阶段成绩、计时和最终指标。两个额外字段是后补的分批核查与精度核查。[原始记录](results/original-1.json)、[第一次诊断](results/repeat-1.json)、[第二次诊断](results/precision-1.json)均随附。程序核对两次诊断的训练计数与输出，绝不对这三份记录取平均。
- [分批读出表](results/readouts.csv)中，`split` 是四域分开前向的正确数之和，`joint` 是合并前向的正确数。`audited` 为 1 时附上预测级对齐和两种只读干预的数据，0 时两套正确总数相等，未额外比较逐张预测。空列表示未测。
- 第一列行号从 0 起。AP 和所有主要判据使用原生前向的四域分开计数。数据划分、所有顺序和启动限制见 [原方案](https://github.com/DLwbm123/OptCL/blob/ce924c6c5e78f57bb71ac181ff294c7dc4e1e364/matrix_independent_v380/protocol_zh.md)。方案中 TF32 的说明须按[后续诊断](readout_zh.md)更正。训练参数和张量为 FP32，禁用的是 CUDA 矩阵乘法 TF32，cuDNN 卷积沿用允许 TF32 的默认值。

## 重新执行独立训练

1. 使用单独的复现实验目录，保留原仓库的相对目录结构和已验证的前轮输入记录。不要在归档结果目录中混写。训练前清单中 `required_gate` 指向的 PACS 记录必须全且有效。训练器还读取前轮进程的真实退出文件，单独复算表格不检查进程文件。
2. 按 [v170 说明](../visual_benchmark_v170/reproduce_zh.md)准备固定修订的 FOGO 训练代码、运行依赖和预训练权重，维持训练脚本使用的相对路径。使用具备 PyTorch 2.7.1、CUDA 12.8、torchvision、NumPy、Pillow 和原训练依赖的单卡环境。检查 CUDA 内存和存储余量。作者提供的 [Office-Home 归档](https://www.hemanthdv.org/officeHomeDataset)仅用于学术研究，不随仓库分发。
3. 新运行的本目录原先无 `results`、`run.exit` 或缓存。按[启动说明](protocol_zh.md)记录设备号与首次准备数据的 Unix 时间，保存归档为 `data/source.zip`，在训练环境运行 `bash start.sh`。启动器会准备输入、检验每个域和每个类别的索引、串行执行各条流，并在异常时保留记录。旧计分记录存在时保护进程将核验并跳过相应行。
4. 运行后整理代码时，将第 1 号专属的故障恢复步骤限定为存在诊断归档的情形，全新目录直接保留首跑输出。此改动不涉及训练器、优化器、计分或诊断阈值。实际使用的版本依次为[首次运行](https://github.com/DLwbm123/OptCL/tree/ce924c6c5e78f57bb71ac181ff294c7dc4e1e364/matrix_independent_v380)、[第一次数值核验](https://github.com/DLwbm123/OptCL/tree/0eed62f5c85807aaf79f542c565bdec6c353cc3e/matrix_independent_v380)和[后续执行版本](https://github.com/DLwbm123/OptCL/tree/eb2d7038a57737a9a62606ad05abea3404deca73/matrix_independent_v380)。跨硬件与软件版本不保证浮点输出逐位相同。
