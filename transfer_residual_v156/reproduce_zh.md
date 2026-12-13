# 复算指南

[运行配置](lock.json) · [旧梯度隔离与输出字段](../transfer_memory_v155/reproduce_zh.md) · [运行环境](results/environment.json)

在本目录运行以下命令。分析需要 Python 标准库和仓库内 v155 的指标定义，绘图还需 NumPy 和 Matplotlib。数值检查另需 PyTorch 和带 HiGHS 的 SciPy。

```bash
python3 -B analyze.py
python3 -B audit.py
python3 -B plot.py
python3 -B check.py
```

训练复用 [v155](../transfer_memory_v155/train.py) 的任务一汇总、互斥新面板、普通训练、动作锁定后离线诊断和读出。需要完整的仓库依赖与同级环境。在独立的同级工作目录准备本版训练脚本、配置、cache 和空 results 目录，建立到 v135 的 external.py、data、resources 只读链接并保留同级语言资源。MODE=check、LANE=0 运行 bash start.sh，检查退出码为零后以 MODE=train 启动四个相同脚本，LANE 依次设为 0 至 3。脚本共享首次启动时间，完整流级记录会在恢复时跳过。

- [配对读数](results/paired.csv)和[汇总](results/summary.csv)沿用 v155 的指标。check_sum 为独立新面板上两条边界翻错率之和，dev_sum 为新开发集相同口径。new_cross 是正确标签战胜所有任务外候选的比例。负变化计数为严格下降，不对单条失分设置否决条件。
- [成对差值](results/contrasts.csv)为 residual 减对应分支。larger 与 smaller 表示数值方向。对翻错率，smaller 为改善。avg 是两个任务完整分数的均值。
- [各项触发](results/events.csv)中的 before 来自同流 maximin，after 来自 residual。trigger 表示初始动作在该项上的一阶收益小于负的数值容差。changed 是平面选择与初始动作不同的数量。独立的单项影响看 protect 与 retain 消融，不把触发次数解释为准确率变化。
- [求解检查](results/solver.csv)内的各目标是实际浮点提议的归一化预测收益，lower 和 upper 限制精确算术下离散目标的最优值，achieved 是实际浮点目标。fixed 没有该项区间。actual 为接受后改动的范数。回退执行普通模型，原提议仍有记录。
- [运行与载荷](results/resources.csv)和[判断](results/decision.json)分别记录流级资源以及分层判断。三个实验问题分开，探索价值、机制证据和是否替换主方案各有独立字段。
- [跨批次观察](results/across.csv)由 audit.py 从 v154、v155 与本轮的逐流表复算，属于辅助描述。只合并共同分支 fixed 和 maximin。各版本主方案仅在自己的类序内与同批 maximin 比较。v154 中额外使用旧开发输入的诊断分支不参与计算。

所有记录只含汇总量，权重、类别向量、单样本信息均不公开也未额外落盘。若日志出现原有 SDPA 滑动窗口提示，已核对此批模型关闭该开关，输入长度不超过 128。
