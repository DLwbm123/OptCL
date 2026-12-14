# v160d　复算和读数

[设定](protocol.md) · [公式](method_zh.md) · [结果](report_zh.md) · [存储起点](results/start.json)

在保留同级目录的副本中，从本目录执行以下命令。数值测试需要 PyTorch，分析使用 Python 标准库，绘图使用 Matplotlib 和 NumPy。

```bash
python3 -B check.py
python3 -B analyze.py
python3 -B plot.py
```

主统计沿用 [v160 复算定义](../transfer_competition_v160/reproduce_zh.md)。主分支 shift，原 v160 为 bridge。旧任务保留与新任务表现均在全部已见类别或完整词表上算。相同开发样本上的 FOGO 记录来自 [v160b 视觉参照](../transfer_replication_v160b/references/results/)。每批按原放宽 gate 独立判定，主比较使用这次运行内各自的 J 和 bridge。所有控制一并报告。

[信号表](results/signals.csv)中的 full、conditional、mass 分别表示在 J 上的完整旧教师损失、旧类条件损失和旧组总量损失。split_error 为逐例恒等式的最大浮点绝对误差。norm_teacher、norm_cond 和 norm_mass 是对应双侧斜对称方向的总范数，尚未做可达量归一化。accuracy 为按完整输出空间计的正确率，单位为百分数。A 和 F 的用途见协议。[复演表](results/replication.csv)中 same 逐项比较旧、新和独立面板上的聚合统计，counts 只比较正确、组内、跨组和被另一任务抢走的计数。与 v160b 对齐模型、种子和类序。

[分支比较](results/increment.csv)为 arm 减 reference。百分制的绝对差为百分点。主要比较给出按类序与种子成对重抽 20,000 次的 95% 百分位区间，视觉两模型共同重抽。其他字段与[原始结果表](results/streams.csv)、[各方案配对](results/contrasts.csv)一致。

训练沿用[原服务器资源与运行方式](../transfer_competition_v160/reproduce_zh.md)。在新副本中提供相同依赖、只读 data、resources、external.py，空结果和缓存目录。先记录起点，使用 `MODE=check LANE=0 bash start.sh` 核查，随后用 `MODE=train LANE=0 bash start.sh` 形式令 LANE 分别为 0 至 3，全部 36 条结束后复算。保留首次启动的时间、种子和已完成文件，六小时上限涵盖恢复。
