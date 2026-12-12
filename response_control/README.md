# 在普通优化器外使用有限更新校正

以下候选共享开发划分，使用各自的新类序与配对对照。`Window` 只访问梯度和参数。[有限更新的最坏代价控制](maps_zh.md)需要各层输入与作用矩阵，直接处理低秩乘积。[双线性约束](bilinear_zh.md)根据有效矩阵梯度建立历史测量，在每个小批次写回后保留这些测量。[逐例余量约束](guard_zh.md)使用真实训练输出，检验缩小共享更新时是否仍答对已经学会的样本。各自的数学性质不能直接推导出最终准确率。

[数学问题和适用边界](theory_zh.md) · [图像接入](../transfer_study_v104/vision.py) · [固定词表接入](../transfer_study_v104/language.py) · [完整运行方式](../transfer_study_v104/run.py)

如果需要每一次优化器更新都保持与当前梯度的内积，同时不给额外步长，可查看[全局步长与一阶作用约束](step_budget_zh.md)和[训练接入](../transfer_study_v116/run.py)。该候选从 [v108 的早期学习诊断](../transfer_study_v108/report_zh.md)单独提出。各候选的开发分数和结论分开保留。

接口只需稳定排列的可写参数和一个可微的当前训练损失。基础优化器可以在每个任务开始时重建。一个窗口可以包含一个或多个小批次。观察面板由当前训练样本组成，前后使用同一批输入、关闭随机增强与 dropout，不更新 BN 运行统计。

```python
from response_control import Window

# 参数顺序、形状和设备在整个训练流中保持不变
control = Window(shared_parameters, capacity=10)
for task in tasks:
    optimizer = make_optimizer(model)
    panel = make_fixed_training_panel(task)

    def observe():
        model.eval()
        return panel_loss(model, panel)  # 返回可微的标量，不能原地修改模型

    for batches in task.windows():
        control.begin()
        model.train()
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model, batch)
            loss.backward()
            optimizer.step()
        report = control.commit(observe)
    control.remember(observe)
```

在卷积模型上可以传入稳定的共享骨干，新增长的分类行仍交给基础优化器。在冻结词表的语言模型上可以只传入 LoRA 的两个因子。控制器不需要访问图像、类别或词表，损失函数负责处理数据与标签。它不修改 `.grad`、动量或冻结权重。基础优化器保留自身的历史，后续梯度在真实写回后的网络上计算。

只支持同设备、可写的 FP32 参数，可用 BF16 前向。需要训练侧知道何时记录历史。跨窗口不能重新排序、替换、合并或重新分解参数。LoRA 的不同因子参数化可能产生不同更新。不提供等价重参数化不变性、分片或多机同步。每个窗口结束后可同时保存模型、基础优化器和控制器的 `state_dict()`。恢复时先恢复权重，按原顺序新建控制器并调用 `load_state_dict()`。控制器不包含基础模型或优化器权重。

运行 `python -B check.py` 可在 CPU 上核对低维原始问题、梯度压缩误差、内存淘汰、状态恢复、试探失败的回滚，以及卷积模型和因果注意力中冻结参数与优化器状态的完整性。依赖 PyTorch、NumPy、SciPy。

## 对矩阵乘积直接写回

这个版本显式给出可写层。传入一组普通线性层与非分组卷积，或同一输入宽度、同一秩的双因子模块。因子模块的 `a` 和 `b` 按从右到左的顺序作用。使用填充时传入单批有效长度。观察函数只做确定性训练面板前向，不要求梯度。每个任务的第一次 `begin` 记住任务入口直到 `finish`，与前面每个窗口重设入口不同。

```python
from response_control.actions import Control

rule = Control(layers)
for task in tasks:
    rule.begin(task.observe, task.lengths)
    for epoch in task.epochs:
        train_epoch(epoch)
        evidence = rule.commit()
    rule.finish(task.observe, task.lengths)
```

目前为单卡研究代码，跨任务仅保留输入统计。运行时保留任务入口与临时计算，尚无该接口的中途快照恢复。完整调用见[训练脚本](../transfer_study_v106/run.py)。
