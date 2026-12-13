# v158b　复算和复跑

[协议](protocol.md) · [配置](lock.json) · [推导](method_zh.md) · [结果](report_zh.md) · [服务器环境](results/environment.json)

## 复算

在本目录依次运行。分析依赖 Python 标准库和仓库中既有的计分定义。绘图需要 NumPy、Matplotlib，数值检查需要 PyTorch 和带 HiGHS 的 SciPy。

```bash
python3 -B analyze.py
python3 -B replication.py
python3 -B plot.py
python3 -B check.py
```

[训练代码](train.py)复用 [v158 的训练入口](../transfer_exchange_v158/train.py)和 [LP 求解](../transfer_exchange_v158/allocation.py)。原入口增加可选选择器与候选锁定后的审计回调，默认行为不变。复跑需按 [v158 说明](../transfer_exchange_v158/reproduce_zh.md)准备合法资源和独立的空结果目录。保留 v158 的汇总文件以便交叉验证。先检查 GPU 运行，再训练四路。启动脚本读取当前目录的 start_epoch，共用预算时需在首个运行前继承原时钟。全体正常结束再读取流级结果，同一批次不能混用其他配置的输出。

## 文件说明

- [逐流结果](results/paired.csv)和[汇总](results/summary.csv)沿用原指标。risk、check、new 分别表示选向 A、独立 B、新开发 D。repair 后缀表示在普通终点原跨组失败者上预测的镜像分数增加，preserve 后缀表示原胜者预测损失下降。两者均按面板总人数归一。old_linear 与 old_ce_gain 分别是旧开发完整交叉熵的预测和实际下降，teacher 是在新输入上计算的教师代理预测下降。
- [对照差](results/contrasts.csv)为本次主方案 repair 减各对照，up、down 统计正负条数。new_cross_won 为原失败者变成功的占比，new_cross_lost 为原成功者变失败的占比，二者单位都是全体 D 的百分点。后者上升意味着翻错增加。new_won 和 new_lost 对应完整预测。
- [求解记录](results/solver.csv)的 changed_pool、changed_parent 分别为不同于 P、exchange 的平面数，retained 为旧教师预测收益相对 P 的比例，repair 为两半纠错收益的平均值。仅 LP 方案有上界与间距。数值可行的解可能与 P 相同，回退次数单独统计。[资源](results/resources.csv)记录左右两个半份上的初始失败数、时间与内存。
- [判断](results/decision.json)按预设两批分别作出。recovery_transfer 仅在相对 exchange 新跨组纠错率提高、净正确率提高且旧完整不降时为真。desired_tradeoff 指相对 P 旧完整不降且新跨组正确率严格提高。
- [去掉一组类序](results/leave_order_out.csv)以本补验的 repair 为对象。另做[原主方案复现](results/replication.csv)，只比较两轮都完整出现的 exchange 与普通终点、P、free、local，按各批类序内三模型等权后汇总。original 表示 v158 的 18 条流，repeat 表示本次新 18 条流，both 是全部 12 个不同类序与种子的描述性统计。loo 为每次去掉一组后的区间。后者不参与门槛判定，也不把共享同一开发数据来源的多次测量当作独立测试集。

检查用 150 组原问题和 75 组补验的穷举包络，另测并列边界、无纠错样本时的零梯度和两侧梯度符号。公开文件不含数据、权重、单样本输出、梯度或第三方模型资源。
