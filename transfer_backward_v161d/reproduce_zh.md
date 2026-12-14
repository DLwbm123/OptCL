# v161d　复算与审计字段

[预设](protocol.md) · [推导](method_zh.md) · [结果](report_zh.md) · [模型表](results/tables.md)

保留完整仓库的同级目录，Python 3.10 或更新版本。读取汇总和重算区间只需要标准库，绘图还需要 NumPy 与 Matplotlib。数值检查需要 PyTorch、SciPy、NumPy。可以在本目录运行以下命令。

```bash
python3 -B check.py
python3 -B analyze.py
python3 -B tables.py
python3 -B plot.py
```

[数值检查](check.py)构造只有两个正交斜对称基的解析问题。若新目标均为第一轴，旧约束沿第二轴减第一轴的单位方向，容许下降量为 s，则最优新响应为 (s + √(1−s²))/√2，直到 s 达到 1/√2，此后为 1。检查四个解析值、十个随机问题上的三十个凸组合，再复用 [v161b 的路径导数及奇异值检查](../transfer_path_v161b/check.py)。

## 行为与得分

- [复演表](results/replication.csv)对照 v161b 的六个同流分支，same 比较全部统计，counts 比较正确数、组内正确、组外错和被相对任务抢走的数目。新旧增量一律对本次同流参照计算。
- [逐步求解](results/steps.csv)的 position 按前向次序从一编号，执行顺序相反。joint_new 是共同解在四个新目标中的最低归一化预测下降，predicted 是实际验收方向的对应值，未成功改向时为零。share 是使用条件解的比例。旧余量为当前路径相对 v160e 的真实代理改善量，floor 为线性预测下限。spent 表示该次改动后至少一项余量比上一次少，未必用尽。数值比较按[锁定误差](lock.json)。
- [试验表](results/tests.csv)每行是一次试角或插值，prefix 检查逐步验收，pressure 和 teacher 仅在走完全部步骤时才评价。count、ce 和 risk 是走到的最后位置的验收。所有改变均发生在生成元方向，保持原旋转步数和每侧角度。改向幅度 tilt 与原旋转角度 degrees 含义不同。
- [终点改动](results/edits.csv)和[汇总](results/behavior.csv)中，edits 是实际改向轨迹数，slots 是逐个尝试的位置数，changed 为接受改向的位置数，projected 是证书合格的条件求解数，projections 是实际混入非零条件方向的位置数，releases 为涉及轨迹数，uses 是至少耗用一种代理余量的位置数。单次整条路径的 relative 对照沿用原方式，逐位置求解列不适用，详情在原始的 actions.arcs。相对位移 relative、选向 A、F、独立 B 和开发读出增量以 v159d 为起点。edit 的分子是相对 v160e 的改动，分母同为 v159d 相对任务切换点的矩阵位移范数。
- [分模型与方法](results/summary.csv)、[逐条得分](results/streams.csv)、[配对差](results/effects.csv)、[逐类序配对](results/paired.csv)、[追回新分和保留旧分](results/recovery.csv)、[同等旧分参照](results/frontier.csv)继承 [v161b 统计约定](../transfer_path_v161b/reproduce_zh.md)。视觉先在同类序内等权，再按类序与种子联合重抽 20,000 次。区间只作描述。冻结视觉 FOGO 与 v160e 同一组外部参照。语言普通训练用 AdamW。
- [时间与存储](results/resources.csv)包括同次所有控制分支。[配置](lock.json)列明训练步数、额外计算和选择范围。未将同次全部试验的总耗时解释为单个方法的用时。

训练复用 [v161 环境](../transfer_reserve_v161/reproduce_zh.md)。在新的隔离运行目录准备 data、resources、external.py 及空缓存与结果目录，记录[存储起点](results/start.json)。运行 `MODE=check LANE=0 bash start.sh`，确认通过后以 `MODE=train LANE=0 bash start.sh` 启动四路，分别设置 LANE 为 0 至 3。保持原始计时，单次六小时、系列总共 85,000 秒。四路全部正常退出并核对 36 条后读分。
