# v159d　复核和重算

[预设](protocol.md) · [固定配置](lock.json) · [结论](report_zh.md) · [环境](results/environment.json)

## 复算

从本目录运行。统计只依赖 Python 标准库、同一仓库的计分定义、36 个流级文件及前三轮已发布的 paired 和 finite 表。绘图需要 Matplotlib。数值检查需要 PyTorch、NumPy 和支持 HiGHS 的 SciPy。

```bash
python3 -B analyze.py
python3 -B plot.py
python3 -B check.py
```

[确认检查](check.py)核对发现阶段和确认阶段的算法、预算、门槛及分支，验证 12 组新的类序与种子跟 v159、v159b、v159c 不重复。CPU 和 GPU 都可执行。实际训练入口只调用[上一轮原始脚本](../transfer_joint_v159c/train.py)，工作目录提供新的固定配置及独立 results。维护 v159c 的既有训练环境、合法资源、只读链接和缓存路径，按[同样的四路启动方式](../transfer_joint_v159c/reproduce_zh.md)依次做校验并执行四路。共用整轮首次校验时钟。四路全部正常结束，结果共 36 条，再进行分析。训练、选向与评估顺序未改动。

## 统计约定

普通训练终点为 W，H 为同流重新计算的 v158c 双约束解。确认对象 joint_net 仅使用上一轮已实现的[净错误上界](../transfer_signed_v159b/method_zh.md)与[归一化共同下降](../transfer_joint_v159c/method_zh.md)。完整预测始终使用全部已见类别或全词表。旧分、新分和二者等权均值都按流等权汇总。选向 A、独立当前样本 B、新开发 D 在原始记录中分别叫 risk、check、new。A 上的旧教师交叉熵由当前任务输入计算。旧开发分只在锁定后读出。确认阶段跟探索阶段使用相同的任务来源。

- [四批判定](results/decision.json)的 exploration_pass 比较普通训练，tradeoff 比较 H。每批九条流，不把一个模型的多条记录当成多个模型。净目标的差值看 net_vs_H，原有 bound_vs_H 是 v159 初版损伤。两者均乘以 100。所有原始动作，包括未改动和回退到 H 的结果，均在[逐流配对](results/paired.csv)及[分组汇总](results/summary.csv)中。
- [类序配对差](results/by_order.csv)与[重抽样表](results/sensitivity.csv)均用 joint_net 减对照。每个类序先合并同一类序的三个模型。对模型单列时，保留该模型在这个类序上的差。对 12 个类序有放回地抽 12 次，重复 20,000 轮，所有比较共用同一组类序索引。排序后取第 500、19,500 个值为百分位区间端点。另列每次删除一个类序后的最小、最大均值。由于数据来源和任务设置相同，区间不表示独立测试集上的泛化保证。[探索与确认对照](results/replication.csv)分开列出两个阶段。
- [逐流诊断](results/tracking.csv)和[诊断汇总](results/tracking_summary.csv)仅含本次确认分支相对 H 的变化。teacher_gain 和 old_ce_gain 是 A 教师损失、真实旧损失的下降量。net_gain 是净错误上界下降量，可分解成翻错上界下降加纠正收益上升。new_lost、new_won 是各自相对 W 的事件率再减 H 对应率。h_lost、h_won 是从 H 到候选的直接事件率。两组相减所得的净准确率差相同。within_stream 对应旧分不降且新分提高。up、down 为数值上升、下降条数。
- [互斥错误分解](results/partition.csv)使用[计分代码](../transfer_memory_v155/summary_state.py)中完整正确等于组内获胜和组外获胜的交集这一关系。令百分制完整正确率、组内胜率和组外胜率分别为 a、i、o。仅组内失守率为 o−a，仅组外失守率为 i−a，同时失守率为 100−i−o+a。表格给出动作减对照的变化。三项错误变化相加为完整准确率变化的相反数。它们描述终点错误构成，实际逐例状态转换见 h_lost 和 h_won。
- [求解与验收](results/candidate_counts.csv)、[共同求解](results/common.csv)、[直接事件](results/transitions.csv)、[各方案变化](results/outcomes.csv)、[候选记录](results/trials.csv)、[算力](results/resources.csv)和其他列沿用 [v159c 的定义](../transfer_joint_v159c/reproduce_zh.md)。outcomes 中的 old、new、avg 均相对 H。新分支的[相对差值](results/differences.csv)以 joint_net 为主，保留[原始指标对照](results/contrasts.csv)和[删组结果](results/leave_order_out.csv)。

- [四轮共有对照](results/original.csv)为额外的回顾性描述，限于 v159 至 v159d 均执行的分支。每轮分别列出，也按 90 条流等权汇总，覆盖 30 组类序。changed_from_h 只表示与 H 的改动，其他升降项以 against 列为参照。联合净上界没有进入这份合并表。

公开材料只含代码、冻结设置、汇总记录与图表。训练资源、输入、逐例模型分数、梯度及参数不进入仓库。
