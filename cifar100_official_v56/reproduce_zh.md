# 复算入口与数据边界

## 不用 GPU 的复核

在包含完整 results 的发布版本中，先运行本目录下的 check.py 和 check_geometry.py。它们用随机分数或人工特征检查评价路径、响应矩阵和日程求解。再运行 audit.py、decision.py、decomposition.py、geometry.py 和 figures.py 生成配对表、分层检验、分解、目标差与图形。需要 NumPy、SciPy、Matplotlib 和 PyTorch。人工分数检查另需 torchvision。计算只读取已发布的任务矩阵、训练汇总及末轮计数，不需要测试图片。没有结果文件时不要把人工检查当作真实评估。

完整数据发布后，建立上述两组表格，再回到仓库根目录执行以下命令。合表依赖已发布的 v102、v103 结果，另需 ReportLab 和 Poppler。

```bash
python -B response_attribution/analyze.py complete
python -B paper_evidence/analyze.py
python -B paper_evidence/combined.py
```

## 完整复现

从同一 Git 提交保留以下相对关系。在独立工作目录运行，避免混入其他阶段输出。

```text
root/
  response_optimizer/
  cifar100_reference_v36/adapter.py
  cifar100_readouts_v49/run.py
  cifar100_schedule_v52/schedule.json
  pacs_gate_v16/
    worker.py
    memory.py
    reference/
    cache/hub/checkpoints/resnet18-f37072fd.pth
  run/
    run.py
    lock.json
    data/train
    data/test
```

reference 目录来自 [FOGO 固定提交的 domain_il_pacs](https://github.com/CruiseResearchGroup/FOGO/tree/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_learning/domain_il_pacs)，保留原 models、interventions、train.py 和 fogo_config.py。工厂由 [v16 worker](../pacs_gate_v16/worker.py) 中对应函数加载，避免导入训练 CLI。图像使用 CIFAR-100 Python 版的原始两个文件，可以链接已有数据。初始化来自 torchvision ResNet-18 ImageNet V1。无需 PACS 数据，目录名沿用已有预训练参照。原图、第三方源码和模型权重不随此仓库分发。

在预先配置好的单卡 CUDA 环境中，将 BASE 指向上图 pacs_gate_v16 目录的绝对路径。以 run 为工作目录，使用 [v17 启动模板](../pacs_attribution_v17/start.sh) 的等价环境。模板中的虚拟环境、设备和相对路径是原服务器设置。训练实际入口为 `python -u run.py`，外层保留硬时限和空间限制。确认 BF16 可用，设置 CUBLAS_WORKSPACE_CONFIG 为 `:4096:8` 并将 BLAS 和 OpenMP 线程数设为 1。运行环境版本和设备类型由训练入口写入 environment.json。

程序在每个任务完成后原子写入单条轨迹的 JSON，固定配置下不会覆盖完整的十任务轨迹。故障恢复时从未完成的整条轨迹起点重跑。不要复用含不同代码、参数或数据划分的同名结果目录。正式输出中不保存图像、逐图分数和模型检查点。最终把所有完整的 JSON 放在本目录的 results 下进行离线复核。
