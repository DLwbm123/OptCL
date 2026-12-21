# 用普通 PyTorch 训练循环接入累计梯度优化器

[单文件实现](optimizer.py)只依赖 PyTorch。默认值对应 [v244 的参数表](../matrix_dual_v244/plan.json)，其中初始结构系数的分母权重为 80。它是方便接入的研究候选。实验原件保留在各版本目录，含额外的统计和图捕获代码。

```python
from matrix_evidence.optimizer import ContinualMatrix

opt = ContinualMatrix(model.parameters(), lr=0.1)
for batches in streams:
    for batch in batches:
        opt.zero_grad(set_to_none=True)
        loss = trainer.total_loss(model, batch)
        loss.backward()
        opt.step()
    history_bytes = opt.finish_task()
```

示例中的 `streams` 和 `trainer` 由调用者提供。已有 DER++ 训练循环继续维护自己的缓存、总损失、梯度裁剪及调度。在原优化器的更新位置调用 `opt.step()`，不需要把任何缓存传给优化器。当前任务训练时只用本批次的损失。采用梯度累积或混合精度时，在合并各项梯度、还原梯度尺度并完成既有裁剪后更新。每次有效更新只调用一次。

## 参数随任务变化

固定模型可以连续使用同一个实例。若训练器在边界增加参数、移除旧参数或冻结旧行，在完成上一个阶段的 `finish_task()` 后调用

```python
opt = opt.rebind(p for p in model.parameters() if p.requires_grad)
```

返回的新实例保留同一参数对象的历史，新对象重新估计初始结构，学习率恢复构造时的基准值。外部调度器需要绑定新实例。把整层复制成另一个参数对象时无法自动判断哪些行共享历史。百类开发训练器使用[旧行冻结、只传新参数块及其梯度的适配器](../matrix_transfer_v231/study.py)，这个操作属于模型的增长方式。固定头训练不需要该适配器。

## 状态、边界与适用范围

- 只传入一组稠密 FP32 或 FP64 主参数。矩阵按第一维展平其余维度，向量和标量使用缩放梯度。矩阵提议半径乘以当前学习率与基准值之比。只改初始学习率会影响向量的绝对步长，矩阵的基准幅度由 `rms` 控制。
- 阶段内保留动量、入口参数、交替位移和部分累计梯度等优化器状态。结束时仅保留初始化分数、参与标志、两侧低秩因子。单个 $m\times n$ 矩阵的两个因子至多有 $k(m+n)$ 个数，$k=\min(8,\max(1,\lfloor\min(m,n)/4\rfloor))$。返回值只计算边界张量的有效字节，训练峰值更高。
- 不调用边界函数时可以运行一个长流，无法形成这里分析的跨阶段低秩历史。调用顺序为最后一步、边界压缩、下一阶段。阶段内恢复需同时恢复模型参数和优化器 `state_dict()`，由调用者负责保持相同参数顺序和调度。
- 采用稠密总梯度与小侧 Gram 矩阵的特征分解。暂未验证分片优化、稀疏梯度和超大型嵌入。求解器保证的是给定历史近似下的局部一阶约束，不能保证实际训练损失逐步下降或消除遗忘。

[CPU 验证脚本](check.py)在多层感知机、卷积网络和 Transformer 上用合成数据独立反传。共 342 次参数更新逐元素与原实验代码一致，包括 9 次中途恢复、9 次跨阶段压缩和参数集合更换。该检查验证实现等价性，效果证据见[开发报告](README.md)。
