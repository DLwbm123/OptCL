# v158　重算、运行和数据口径

[冻结协议](protocol.md) · [设置](lock.json) · [服务器环境](results/environment.json) · [方法](method_zh.md) · [结果](report_zh.md)

## 重算已发布结果

在本目录运行。分析与诊断只依赖 Python 标准库和本仓库 v155、v157 的计分模块，绘图需要 Matplotlib 和 NumPy。数值校验额外需要 SciPy 的 HiGHS 和 PyTorch。没有中文字体时图中使用英文。

```bash
python3 -B analyze.py
python3 -B audit.py
python3 -B plot.py
python3 -B check.py
```

校验包括 2 至 6 个平面的 150 组穷举、一个必须跨平面补偿才能严格改善的二平面例子，以及奇数边长和卷积矩阵的左右两侧旋转。穷举检验已采纳解可行且上下界包住真实离散最优值，允许舍入后的离散解存在目标差距。

## 重新训练

沿用 [v157 环境及目录结构](../transfer_consensus_v157/reproduce_zh.md)。在干净副本中保留同级依赖目录及合法取得的语言资源，创建空的 results 和 cache，按原环境关联 v135 的 external.py、data、resources。不要将历史输出放入新训练目录。用 GPU 5 执行 `MODE=check LANE=0 bash start.sh`，成功后用同一个起始时钟启动四路 `MODE=train LANE=0 bash start.sh`，其中 LANE 分别取 0、1、2、3。训练使用现有启动器和环境脚本，GPU 通过物理卡 UUID 选择。检查全部四路零退出和 18 个流文件后再重算结果。全流程上限三小时。完整流可跳过，不能混用不同设置下的记录。

[训练](train.py)按每条流一次训练、同一终点多个候选执行。决策阶段只使用切换点信息和当前任务允许的输入。锁定全部权重后，才计算新保留集和旧开发集上的一阶梯度及指标，最后恢复原终点。语言模型按原配置使用全词表，服务器上的模型配置关闭了滑动窗口。库仍会输出 SDPA 相关通用提示。未改动注意力实现。

## 主要输出

- [逐流结果](results/paired.csv)与[汇总](results/summary.csv)中 risk 对应选向 A，check 对应独立 B，new 对应新开发 D，old 对应旧开发集。准确率为百分制。delta 是相对同流普通终点的变化，avg 为旧、新完整准确率各半。within 是组内正确率，cross 为胜过所有组外输出的比例，vs_old 与 vs_new 只和另一任务的候选比较。语言任务的其余词元也有竞争资格，需分开解读。获胜和翻错人数都以整个面板人数为分母。
- [配对差](results/contrasts.csv)及[逐流差值](results/diagnostics.csv)均为 exchange 减 against。up、down 为正负差值条数。old_ce_gain 为普通终点减写回后旧完整交叉熵，old_linear 是同一损失在终点梯度上的预测下降，old_remainder 为实际减预测。带 loss_gain 的字段对应固定原获胜集合的跨组损失下降，不能与完整交叉熵混用。new_raw、check_raw 为对应跨组一阶下降，linear 为容量归一化的值。审计中符号相反的计数是独立诊断。
- [求解记录](results/solver.csv)中 teacher、reference 是未归一化的实际参数变化与旧教师梯度的负内积，retention 是二者之比。released 和 restored 按最大可行教师下降归一。每个方案的 objective 按自身分歧扣减计算，robust_objective 按同一逐平面低值定义比较，gap 是上界减实际目标。求解器专有字段在旧方案中留空。changed 对比 P，active 对比零动作。
- [资源记录](results/resources.csv)包含流级时间、峰值显存、旧任务压缩汇总字节数及校准和求解统计。时间为共享 GPU 上测得的墙钟时间，各流有重叠，不能直接相加。审计与所有候选的总时间不能用作单独优化器训练耗时。
- [判定](results/decision.json)按首批和复核批分别应用探索 gate 和目标取舍。另有[每次去掉一个类序](results/leave_order_out.csv)的描述性敏感性分析，每次去掉同一组的三个模型，不把它用作通过条件。

公开文件只包含代码、预设、流级与聚合统计及图表。模型参数、样本、逐例记录、第三方资源和梯度向量均未发布。
