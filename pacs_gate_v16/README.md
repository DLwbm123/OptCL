# ResNet-18 两域 PACS 验证

[冻结设计与通过条件](protocol.md) · [目标响应和不确定性记忆](memory.py) · [训练与成本记录](worker.py) · [配对与决策](study.py)

四个优化器分别从同一预训练模型开始进行 Photo→Sketch 和 Sketch→Photo 训练。判定集揭晓前先用独立校准集选择各自全局学习率。两域通过全部性能条件后才使用保留集进行四域 EWC 和 DER++ 组合实验。

复现时在 data 盘独立目录建立 reference、cache、results，将官方 FOGO 固定提交的 continual_learning/domain_il_pacs 内容放入 reference。按协议下载 PACS parquet 至 cache/source.parquet，将 torchvision 的 resnet18-f37072fd.pth 放入 cache/hub/checkpoints。prepare.py 需要 PyArrow 和 Pillow，其他入口使用 PyTorch、torchvision、NumPy、SciPy、einops。执行 `python prepare.py`，将 worker.py、study.py 分别以 job.py、driver.py 作为入口，放置同目录的 memory.py，使用 start.sh 绑定 GPU 并执行全部阶段。完整协议只使用可见训练数据更新记忆；并发耗时和资源占用单独报告，性能通过后由同一驱动进入四域主表。
