# v161b　同路径方向实验复算

[实验预设](protocol.md) · [公式](method_zh.md) · [报告](report_zh.md) · [完整表格](results/tables.md) · [运行起点](results/start.json)

在本目录操作，保留同级源码。Python 3.10 或更新版本，几何核验需要 PyTorch、SciPy 和 NumPy，统计与表格仅用标准库，绘图还使用 Matplotlib。

```bash
python3 -B check.py
python3 -B analyze.py
python3 -B tradeoff.py
python3 -B tables.py
python3 -B plot.py
```

- [数值检查](check.py)在非整块形状和卷积展平矩阵上比较三步复合映射的自动微分和中心差分，检验零改向复演和各候选幅度的奇异值。实际运行逐条核对从 v159d 到 v160e 的原路径。共用终点与原记录的一致性见 [replication.csv](results/replication.csv)。same 比较全部聚合统计，counts 只比较正确、组内、被组外抢走和被另一任务抢走的计数。
- 各 pair 记录保存同一基础训练轨迹上的所有分支。A 和 F 选向，B 与旧、新开发分在所有分支封存后评价。沿用 [v161 的统计口径](../transfer_reserve_v161/reproduce_zh.md)。[汇总](results/summary.csv)、[主比较](results/effects.csv)、[逐类序记录](results/paired.csv)和[保留与追回比例](results/recovery.csv)均在舍入前计算。视觉每个类序同时抽取两个模型，20,000 次百分位重抽只作描述。图像训练为 Adam，语言为 AdamW，外部 FOGO 复用 v160e 同组次。
- [动作](results/actions.csv)的 degrees 是原有累计角度参数之和，relative 为终点相对 v159d 的移动除以 v159d 相对切换点的矩阵位移范数。该表的 attempts 表示终点是否有原旋转。实际改向次数见 [edits.csv](results/edits.csv)。tilt 指改变生成元的球面角度，edit 表示相对 v160e 终点的改变量除以相同分母。no_path 为原方案没有可旋转路径，flat 为没有严格共同下降，rejected 为试验的改向都不通过。三种情况均保留 v160e。每步实际约束误差、组内与组外信息见 [steps.csv](results/steps.csv) 和 [tests.csv](results/tests.csv)。
- [行为汇总](results/behavior.csv)中 rest、multi、third 按原路径累计接受次数统计，edits 是实际改向的轨迹数。prefix 是整条路径通过原有逐步验收的候选数，veto 是其中至少一项终点旧条件不通过的次数，no_final 仅记录该值。a_delta、fit_delta、check 与 new 是 A、F、B 和新开发集相对同流 v159d 的准确率变化。teacher 和 pressure 是相对原 v160e 的旧代理变化，参考分支本身记零。没有保留任何单样本读出。

- [权衡分析](tradeoff.py)读取已完结的[首轮](../transfer_reserve_v161/results/streams.csv)和本轮逐流表，输出 [discovery.csv](results/discovery.csv) 和 [frontier.csv](results/frontier.csv)。这是主实验启动后、读取本轮分数前增加的描述性分析，不参与候选决策、验收或放宽 gate。固定旧分下限为被分析方法的平均旧分。参照为同流普通训练、integer_repair、v159d、最多两步和 v160e 五个终点，可以按与输入、模型、种子和类序无关的概率随机选择一个终点。枚举单个终点和两两连线与旧分下限的交点，取新分最高者。线性目标、概率归一化和一条旧分限制保证只需考察这些点。若没有可比的终点或组合则留空。这个分数使用已知开发均值，只衡量和有限参照的关系。它不是最优上界，实际预测没有加偏置、混合权重或按样本切换方法。
- first、second、p_first 给出两个参照及第一项的概率。above_new 是在该下限下多得到的新分，above_old_bound 是超出五个参照最高旧分的量。min_weight 和 max_weight 给出使该方案在旧分权重为 p、新分权重为 1−p 时均值不低于五个参照的区间。equal_advantage 用 p 等于一半。与同流 v160e 相比，live 指至少一项严格提高且另一项不降，both_up 是其中两项均提高的组数。trade 指一升一降，dead 指至少一项下降且另一项不升，tie 表示双平。该分析没有校正跨方案选择的偏差。

训练采用 [v161 的运行环境](../transfer_reserve_v161/reproduce_zh.md)。在新运行目录准备只读 data、resources 与 external.py 链接及空结果和缓存目录。记录磁盘基线，执行 `MODE=check LANE=0 bash start.sh`，通过后令 LANE 分别取 0 到 3，以 `MODE=train LANE=0 bash start.sh` 启动。保留首次时钟和完整记录。单轮六小时，系列上限 85,000 秒。36 条全部结束后再读取结果。
