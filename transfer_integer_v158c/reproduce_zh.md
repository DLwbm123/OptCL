# v158c　复核过程

[协议](protocol.md) · [求解说明](method_zh.md) · [服务器环境](results/environment.json) · [报告](report_zh.md)

在本目录依次运行下列命令。结果复算使用 Python 标准库。绘图需要 NumPy 和 Matplotlib。数值检验需要 PyTorch、NumPy 和带 HiGHS 整数求解器的 SciPy。训练环境使用 SciPy 1.13.1。

```bash
python3 -B analyze.py
python3 -B replication.py
python3 -B plot.py
python3 -B sensitivity.py
python3 -B check.py
```

[训练入口](train.py)复用前两轮的选择、记忆、训练与锁定后审计。原 [LP 求解器](../transfer_exchange_v158/allocation.py) 增加可选的整数解改进回调。原 [纠错选择器](../transfer_recovery_v158b/train.py) 仅当显式给定新方案名和回调时调用新逻辑。默认配置沿用原取整结果。重跑环境和初始时钟沿用 [v158b 的复跑方式](../transfer_recovery_v158b/reproduce_zh.md)。复跑时需单独准备干净的输出目录并保留同级代码和已获授权的资源。硬超时由原起始时钟统一计时。整数子问题有节点和秒数限制，达到时间限制时不同硬件可能得到不同的可行候选。

- [逐流](results/paired.csv)、[汇总](results/summary.csv)、[与对照的差](results/contrasts.csv)和[按类序剔除](results/leave_order_out.csv)沿用 [v158b 的计分](../transfer_recovery_v158b/reproduce_zh.md)。这里主方案为 integer_repair。所有差值均为同流配对。真实收益由完整准确率衡量。D 新跨组正确率额外拆分为原错后对与原对后错的比例。
- [数值对照](results/rounding.csv)和[汇总](results/rounding_summary.csv)按同一约束将新整数解与原取整配对。gap 是全问题上界减已验证目标，previous_gap 是原差距。old、new、avg、new_cross 以及 objective 等均为新解减原解。same_pool、previous_pool 为新旧解实际与 P 相同的条数。improved 表示目标差超过 1e−8。attempts 为运行子问题次数。non_optimal_status 统计子问题未返回最优状态的次数。候选是否采用由实际可行性和目标严格改善决定。
- [求解信息](results/solver.csv)中的 changed_parent 统一指和原始 exchange 不同的平面数，[判据](results/decision.json)中带 integer_exchange 的字段则与加强后的该方案比较。每条原始 JSON 的 plan.bounds 保存了子问题规模、状态、是否有可行候选以及是否提升。[资源](results/resources.csv)是同一终点上所有动作与审计的合计。
- [跨轮复现](results/replication.csv)仅使用三轮中原封不动的 exchange、base、pool、local、free。按 18 个不同的类序与种子等权汇总，每组有三个模型。up、down 按类序计数，loo_min、loo_max 为去掉任一类序后的均值范围。可对照 [每个类序的配对差](results/by_order.csv)。这项描述性分析没有混入本轮新增的整数求解方案，不能作为正式测试或独立同分布的显著性检验。

[教师保留记录](results/teacher.csv)从三轮的原始求解记录提取同一 exchange 方案的实际预测保留率、释放、补回与准确率变化。分母统一为同流 P 的实际教师预测下降。

若从训练重新生成全部输入，先完成[分批长度核查](width_zh.md)中的 audit 与 width 两步，再重算表格。原始 A 计数有差异时分析脚本必须读取相应 audit 文件并验证重放，不能静默忽略差异。width 文件只作为独立的敏感性输入。

[检查脚本](check.py)在原有数值检查基础上增加 64 个可穷举的小问题，核对候选可行、原目标不减、两种解法的全问题上界相同以及真实离散最优值位于上下界之间。没有将数据、模型、样本级结果、梯度或外部资源打包。
