# 复算方向与回退量

在版本目录运行 `python3 -B analyze.py`，使用标准库从九份 pair 文件复算。绘图运行 `python3 -B plot.py`，依赖 NumPy 和 Matplotlib。训练环境、模型资源和队列入口沿用 [v144](../transfer_transport_v144/reproduce_zh.md)。新的运行目录准备相同资源链接、空的 results 与 cache。先以 `MODE=check LANE=0 bash start.sh` 做小矩阵核对，然后分别在四条队列以 MODE=train、LANE 0 到 3 执行相同启动器。

[小矩阵检查](check.py)包含奇数维、单行或单列、卷积矩阵和同形多矩阵。检查随机左右符号控制保留奇异值和逐元素绝对值，当前训练梯度保护，以及选定侧的预测回退量不会增加。真实训练记录范数残差，不在训练中做奇异值分解。

- [逐条分数](results/paired.csv) 在完整类别或全词表评估。old_inside、new_inside 分别限定在所属任务内。delta 相对同一流的普通训练，单位为百分点。two_snapshots_mib 为上一任务位移及任务二入口矩阵的理论容量，未含运行临时量。
- [三个时间点](results/trajectory.csv) 的 erosion 依照[公式](method_zh.md)计算，ratio 是回退量除以同流同一时刻的普通训练回退量，norm_ratio 对应未区分方向的位移范数比。signed 是全部实际位移相对任务一位移的有符号投影系数，允许不同方向抵消。所有分支都使用真实任务一位移评价。
- [更新检查](results/checks.csv) 的 share 是发生旋转的平面比例，norm_residual 是对新增响应做旋转的相对平方范数残差。目标函数不同的分支之间不能直接比较 score 大小。
- [分组均值](results/summary.csv)按每条流等权，三个模型各三组类序和种子。时间含诊断与同卡并发。[判断](results/decision.json)分开检查旧新成绩、回退量及控制变量。
