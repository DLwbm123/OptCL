# 复算与含义

[配置](lock.json) · [方法](method_zh.md) · [服务器记录](results/environment.json)

在当前目录执行以下命令。前两项只依赖 Python 标准库与仓库内 v155 的读数定义。绘图需要 Matplotlib 和 NumPy，缺中文字体时使用英文。验证需要 PyTorch、NumPy 和带 HiGHS 求解器的 SciPy。

```bash
python3 -B analyze.py
python3 -B audit.py
python3 -B plot.py
python3 -B check.py
```

训练依赖既有 [v156 环境](../transfer_residual_v156/reproduce_zh.md)与共享数据。准备独立同级实验目录和空的 results、cache，保留同级依赖、语言资源及指向 v135 的 external.py、data 和 resources 的只读链接。先设 MODE=check 和 LANE=0 运行 bash start.sh，确认退出为零，再设 MODE=train，在同一设备启动 LANE 为 0 至 3 的四个进程。每条流的编号、顺序和种子在 lock.json 固定，不能复用另一批记录。起始时钟及时间上限由四路共同继承，完整流级输出可在恢复时跳过。

## 数据表

- [逐流结果](results/paired.csv)与[汇总](results/summary.csv)按固定协议逐条记录。risk 对应选向 A，check 是独立 B，new 是新开发 D，old 是旧开发集。所有准确率为百分制，delta 是同流相对普通终点的变化。avg 对旧任务和新任务的完整准确率等权。within 表示正确标签在组内胜出，cross 表示胜过所有组外输出，vs_old 和 vs_new 是仅与另一任务标签比较。other 表示全输出最高分落在另一任务，outside 表示最高分落在两个任务以外。语言任务尤其需要区分这些读数。各指标先按面板人数归一化，各流再等权平均。
- lost、won 分别表示原本正确转错、原本错误转对，占该面板总人数的百分比。in_only、out_only、both 把完整预测原本正确转错的情形按哪条边界失败分开，单位仍为百分比。
- check_linear 与 new_linear 是写回动作在 B、D 跨组梯度上的预测下降比例。分母是该梯度给定允许平面时的最大一阶下降。raw 是未归一化的预测下降，loss_gain 是原先获胜样本的真实损失下降量，除以整个面板人数。nonlinear 是真实减预测，以未归一化损失为单位。获胜集合在普通终点确定，仅在评分过程暂存。
- [主方案与各对照的配对差](results/contrasts.csv)是 consensus 减对照，larger、equal、smaller 分别统计数值更大、相等、更小的条数。看翻错率时越小越好。[预设判据](results/decision.json)将两批探索判断、方向迁移、实际损失、分类表现与同扣减总额对照分开。
- [互评和开销](results/diagnostics.csv)包括各自试探时的 own、交叉评估得到的 other、正偏差 debt、校准系数 gamma、每项方向余弦与跨组单项目标容量。字段 bytes 仅指类别方向压缩数据，不包含任务一快照及临时工作区。choose_seconds 含所有对照。单进程峰值为 PyTorch 分配量。
- [求解器](results/solver.csv)逐项保存原提议的归一化得分和浮点检查结果。effective 为计入相应扣减后的跨组收益比例。actual_norm 是实际动作范数。accepted 为假时改用普通终点，回退后仍保留原始提议的计算数据。changed_pool 是与 pool 选择不同的平面数。
- [符号诊断](results/signs.csv)对比各分支 A、B、D 上的损失与正确率。linear_flip 指 A 的未校准一阶预测为正而对应独立集一阶预测为负。nonlinear_flip 指独立集预测为正而实际损失下降为负。threshold_flip 指实际损失下降为正而跨组正确率下降。accuracy_flip 指 A 跨组正确率未下降但对应独立集下降。这些计数从不同分母出发，不作互斥分类。[轮流去掉一个类序](results/leave_order_out.csv)同时移除该类序的三个模型，再在其余十五条流计算配对差。两张表仅作辅助分析。

重现单次训练需合法取得原环境要求的数据与模型。本目录只有可公开的代码、配置、图表和统计。没有导出逐例预测、旧样本、权重及向量。
