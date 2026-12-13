# 额外约束及复算

[逐步角度公式](../transfer_step_v139/method_zh.md) · [求解器](../transfer_step_v139/turn.py) · [训练器](../transfer_step_v139/train.py) · [本轮控制](check.py)

## 唯一的方法变化

把当前十类训练损失记为 $\ell_{10}$，全二十类交叉熵记为 $\ell_{20}$。同一新标签下，两者满足

$$
\ell_{20}=\ell_{10}
+\log\left(1+\frac{\sum_{k\in\mathrm{old}}\exp z_k}
{\sum_{k\in\mathrm{new}}\exp z_k}\right).
$$

因此两者差值刻画了当前输入上旧类别与新类别的总概率质量竞争。joint 在每个平面选择对教师目标最有利的角度，并同时约束 $d_{\nabla\ell_{10}}(\phi)\le0$ 及 $d_{\nabla\ell_{20}}(\phi)\le0$。这两个不等式不能推出二者的差值必定下降。额外的全类梯度缓存在本次选择中，Adam 依旧只接收当前十行交叉熵对参数的梯度。

两次约束均在本步原始位置线性化。精确的同批有限步检查只作诊断，不参与搜索。四条配对流各对三种方法独立训练第二任务。每条流共用第一任务参数，图像批次与增强固定。

## 复算和重演

在此目录运行 `python3 -B analyze.py`。仅需 Python 标准库、本轮 lock 文件和四份 pair 记录。输出 [配对变化](results/paired.csv)、[分模型汇总](results/summary.csv)、[写回检查](results/checks.csv)、[抽查](results/audit.csv) 和 [逐项判据](results/decision.json)。delta 相对同起点普通训练，within 限制在组内预测。paired 中 relative 为耗时倍数，checks 中 relative 是相对步长的平均修正幅度。抽查中的 current 与 full 为校正后损失减去校正前损失。记录中的完整梯度统计只在 joint 提供。

按 [v139 环境](../transfer_step_v139/reproduce_zh.md) 准备资源和空输出目录。启动方式相同。MODE=check 和 LANE=0 做小矩阵穷举，随后 MODE=train 和 LANE 0 至 3 对应两类序的四个模型起点。四队列共用 start_epoch，全部成功后再复算。保留相邻版本的目录结构，不复用之前的模型或打分结果。
