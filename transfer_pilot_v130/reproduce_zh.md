# 如何复核两任务补偿试验

[配置](lock.json) · [训练和选择规则](protocol.md) · [运行程序](run.py) · [离线复算](analyze.py)

在本目录用 Python 3.10 以上版本执行 `python -B analyze.py` 即可从 results 下的五份配对汇总生成 summary.csv 和 decision.json，复算只用标准库。每行是一种修正，五行共享同一个模型训练过程。人工数值检验 `python -B check.py` 还需要 PyTorch、NumPy 与 SciPy。

## 从头运行

按[原始图像目录说明](../cifar100_official_v56/reproduce_zh.md)保留同级 response_optimizer、transfer_study_v104 和 pacs_gate_v16。使用临时独立工作副本，避免覆盖已有输出。仅需以下只读资源。

- 让本目录 data/train 指向 CIFAR-100 Python 版原训练文件。ResNet-18 读取原缓存中的 resnet18-f37072fd.pth。此实验不打开正式 test 文件。
- 将 [ImageNet 预训练 DeiT-Tiny 的 safetensors](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/blob/80e968688553f219e4a86f940ed945a23709c16f/model.safetensors) 放在 resources/weights.safetensors。严格映射权重，替换预训练分类行，线性层与 QKV 投影保持原布局。无须安装 timm。
- 同级 resources_v104 沿用 [Qwen2.5-1.5B 与 CLINC150 训练分区](../transfer_study_v104/reproduce_zh.md)。保留模型配置、分词器、权重与去重后的训练记录，本地离线加载。
- 仅限符合使用条件的研究教育用途。将 [Simula 的 Kvasir-SEG 原始压缩包](https://datasets.simula.no/kvasir-seg/) 放在 resources/masks.zip。程序在内存中读取 JPEG 和掩码，不在磁盘展开。数据归原权利人所有。
- 策略问题由 [dense.py](dense.py) 确定性产生上下文。目标只供环境计算终点奖励和解析评价，不作为网络输入。

使用支持 BF16 的 CUDA 单卡、原有 v104 的软件环境及 Pillow、torchvision、safetensors。运行入口 [start.sh](start.sh) 绑定原服务器目录结构和设备编号，其他环境需先配置相同资源和设备，并保留首次时钟与预算限制。工作目录是本版所在目录。执行 `bash start.sh` 后在退出码为零时将本目录得到的 pair-1.json 至 pair-5.json 和 environment.json 归入 results，再离线复算。每个模型结束后写出一次记录，恢复时跳过已完整的模型。无模型下载逻辑。

## 代价的口径

history_mib 只计四条历史梯度，不含 T1 参数备份、候选、激活和额外方向。peak_mib 是单个实例运行期 PyTorch 峰值分配量，包含同时保留多组参数供配对评价的成本。controller_seconds 包括历史记录和全部候选的干预计算。seconds 还含加载、训练与评估。以上数据不能当成各个修正单独上线的成本。
