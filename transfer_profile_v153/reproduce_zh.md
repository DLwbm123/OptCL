# v153 复算

在本目录执行以下命令。第一项只使用标准库和已发布的九份 pair 聚合记录。第二项结合 v151 和 v152 的逐流表复算[两批结果](replication_zh.md)，同样只需标准库。第三项调用 Matplotlib，第四项用 NumPy、PyTorch 检验目标值、平移、梯度与重新求根后的数值方向导数。

```bash
python3 -B analyze.py
python3 -B replicate.py
python3 -B plot.py
python3 -B check.py
```

- [各流表](results/paired.csv)中的 old、new 为开发集的统一准确率，within 为组内正确率，cross 是组内能答对但开放已见答案后变错的比例，rest 为再开放到完整词表时的额外损失比例。risk 和 check 为选向与独立面板。lost、won 以相应面板的全部样本为分母，delta 表示相对普通终点变化。准确率和排序差均为百分点。
- [分模型与类序汇总](results/summary.csv)按流等权。auc 是组间排序的百分制 AUC，common 是普通与该分支都能在对应组内答对的共同子集上的排序，delta_common 用同一子集作差。both 合并组内对错和组间排序。具体定义沿用 [v152](../transfer_ranking_v152/method_zh.md)。placebo 和 centered 均为反事实相对普通终点的差值，主结果用原始模型读出。
- [标量及距离核验](results/roots.csv)中的 intercept 只参与辅助目标，来自 logsumexp 分差上的求根。各流表的 bias 是另一种量，表示旋转后最大旧分数减最大非旧分数的平均变化，只用于机制归因。两者不应相互替代。
- [写入明细](results/actions.csv)中 target、length 分别为计划弦长与实际权重改动范数。native、objective 分别为拟合梯度与该方向目标梯度对实际改动的内积。eq 前缀表示等距方向对照，保留所有缩放后读数，线性项符号另查。within_mixture 为条件混合目标的一阶变化。
- [耗时](results/timing.csv)的 reference_seconds 含 v151 各参照的求解。signal_seconds 同时计算五种目标的梯度。all_seconds 为所有候选的准备时间，seconds 含普通训练和所有读出。[判据](results/decision.json)只在各项同时满足时允许扩跑。

训练需要同级的 [v151](../transfer_boundary_v151/reproduce_zh.md) 和 [v152](../transfer_ranking_v152/method_zh.md) 代码、原数据及环境。准备与 v151 相同的只读资源链接、独立 results 和 cache，确认原设备与目录。使用本版 start.sh，MODE=check 和 LANE=0 用于数值验证，MODE=train 时 LANE 取 0 至 3 共用同一首启时钟。新种子的各终点独立训练。代码只读 v151 的配置与函数，不加载其成绩或权重。
