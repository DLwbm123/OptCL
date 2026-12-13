# 等幅复核的复算与适用范围

按 [v157 的运行方法](../transfer_consensus_v157/reproduce_zh.md) 准备同级依赖、只读数据和独立的空输出目录。先以 MODE=check 和 LANE=0 运行 bash start.sh，检查退出为零，再以 MODE=train 和 0 至 3 四个 LANE 运行。使用 [独立新配置](lock.json)。计时包含重试，共享主实验的整体时限保护。运行环境见 [environment.json](results/environment.json)。

本目录的聚合结果可以直接复算。第一项仅使用 Python 标准库和父级仓库中已有的分析代码，第二项需要 Matplotlib、NumPy。最后一项的数值检查还需要 SciPy 与 PyTorch。

```bash
python3 -B analyze.py
python3 -B replication.py
python3 -B plot.py
python3 -B check.py
```

## 配平方式

对第 $\ell$ 个矩阵，将平面角度转换为弦坐标 $x_j=2s_j\sin(\theta_j/2)$，其中 $s_j$ 是该平面中累计位移的范数。平面不重叠，所以该矩阵改动的 Frobenius 范数等于 $\|x\|_2$。以 $a,b$ 表示 pool 和 worst 的坐标，令 $r=\min(\|a\|,\|b\|)$，分别采用 $ra/\|a\|$ 及 $rb/\|b\|$。若任一为零，两者都置零。再分别取上述坐标的一半构成短步对照。

每矩阵改动范数一致，位移旋转仍保持该矩阵的奇异值。缩放的是弦坐标，真实权重差沿旋转弧变化，有限角度下并不严格保持原权重差向量的方向。保留平面和朝向。配平和减半只用于诊断。连续角度可以改变个别平面的拟合梯度约束，不能把配平结果当作可直接部署分支。

## 记录

- [逐流表](results/paired.csv)、[汇总](results/summary.csv)及[配对差](results/contrasts.csv)沿用 v157 读出。配对差取 arm 减 reference。linear 按原离散集合中单独能达到的最大预测下降归一化，作为各组统一标尺。loss_gain 使用普通终点已有跨组优势的样本，改动后允许竞争者变化。分母为整个面板人数。
- [配平检查](results/geometry.csv)中 mismatch 是两个分支逐矩阵实际改动范数向量之差的二范数，除以 pool 的对应范数。positive_planes 是按连续弦坐标计算拟合梯度内积大于 1e−12 的平面数，aggregate_ok 检查实际写回改动的总梯度符号。[原始离散候选](results/solver.csv)单列。
- [校准和开销](results/diagnostics.csv)的 control_cost 是参考 pool 上全额分歧的扣减总量，length 和 permuted 对齐这个值。它们与先前两批的扣减量不同。no_memory 分支在本批使用全额分歧，没有加入 T1 类别方向。旧教师参数仍然需要。[判定](results/decision.json)把探索价值、原始幅度下的收益和两种幅度诊断分开。
- [三批分别复算](results/replication.csv)读取原两批和独立批的同配置分支，分开列出相同配对差。它不将前两批用来发现候选的结果并入独立验证。[留一类序检查](results/sensitivity.csv)每次去掉新批中一个类序对应的全部三个模型，重算另外六条流。两个表仅作事后描述。
