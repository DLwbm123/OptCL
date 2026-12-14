# v159b　复算和运行

[独立协议](protocol.md) · [固定配置](lock.json) · [方法](method_zh.md) · [报告](report_zh.md) · [环境](results/environment.json)

## 从数据表复算

在本目录执行以下三条命令。第一条只需 Python 标准库、同一仓库的前序脚本和两轮的流级 JSON。它先重建本轮的 22 个分支及约束核查，再读取 [v159 已发布的有限动作表](../transfer_boundary_v159/results/finite.csv)作跨批比较。若删去了前序表，先在 v159 中执行其分析脚本。绘图需 Matplotlib 和 NumPy。数值测试还需要 PyTorch 及支持整数规划的 SciPy。

```bash
python3 -B analyze.py
python3 -B plot.py
python3 -B check.py
```

[校验](check.py)会先跑 v159 的数值测试，再穷举四个输出各取三个分值、两个标签下的全部 13,122 对前后分数，覆盖正负分差、并列胜负和纠正收益。另查损失梯度、教师标签位置和分批一致性。训练中逐样本检查净错误上界。复算时逐流验证实测分差统计与常规计分完全一致，以及候选下限、教师损失、距离、计数和回退条件。

## 模型复跑

复用 [v159 环境、链接与四路启动方法](../transfer_boundary_v159/reproduce_zh.md)。需另建本轮空 results、cache 及同义资源链接，保留同级 v159 的源代码。在原环境使用物理 GPU 5 先执行 `MODE=check LANE=0 bash start.sh`，再对 LANE 0 至 3 各运行一份 `MODE=train LANE=0 bash start.sh`，替换对应编号并导出 LANE。复现实验若与主批一起运行，沿用其 start_epoch，使四路和重试共用三小时。待四路退出码全零且本轮 18 条流齐备后再统一分析。无需把原始样本、缓存、模型参数、逐例得分或教师分布写入公开结果。

## 本轮字段

[流级配对](results/paired.csv)、[汇总](results/summary.csv)、[有限写回](results/finite.csv)、[面板汇总](results/bounds.csv)、[配对差](results/contrasts.csv)、[删一类序](results/leave_order_out.csv)、[候选](results/trials.csv)、[求解](results/solver.csv)、[算力](results/resources.csv)沿用 v159 定义。risk、check、new 分别对应选向 A、独立 B、新开发 D。所有准确率差以百分点记，所有边界目标乘以 100，交叉熵使用原单位。

- [整体判据](results/decision.json)按批次输出。exploration_pass 比较普通训练，tradeoff 比较 H。原有 bound 字段表示 v159 的 Q，本轮用于选向的实际目标看 net 字段。
- [迁移表](results/transfer.csv)为 net 相对 H。source_better 等标记沿用 Q，带 net_better 后缀的标记使用本轮净错误上界。lost 和 won 均以面板全部输入为分母。
- [上界分解](results/slack.csv)按动作和面板给出 Q、收紧损伤、纠正收益、净错误上界和实际错误增量，net_slack 为后两项之差。净值为负意味着相比普通终点的错误减少。
- [配对增量](results/increments.csv)用 arm 减 reference，后缀 up 和 down 只表示数值方向。损失改善量以正为好。[教师核查](results/teacher.csv)给出每条流相对 H 的教师损失下降、实际旧损失下降和准确率变化。moved 为是否改变角度。protected 复用 net 的两次求解，没有额外生成候选。
- [原始边界复核](results/replication.csv)只比较两轮均存在的原始 boundary 方案。先在类序和种子内计算配对差，再等权汇总，每次去掉一个类序时同时移除三种模型。up 和 down 统计流数。前一轮没有评估本轮新增的三个动作，不能合并估计它们的效果。
