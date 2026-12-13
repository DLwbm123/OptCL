# v148 复算与实现边界

[实验预案](protocol.md) · [复算程序](analyze.py) · [旋转实现](planes.py) · [响应和对照生成](step.py) · [独立读出](scoring.py) · [分叉训练](train.py)

## 复算

在版本目录用 Python 3 运行下列命令。前两条只使用标准库和已公开的九份聚合记录。第三条需要 NumPy 和 PyTorch，最后一条需要 Matplotlib 和 NumPy。

```bash
python3 -B analyze.py
python3 -B diagnose.py
python3 -B check.py
python3 -B plot.py
```

- [逐切点数据](results/cuts.csv) 按流、切点、时点和分支给出全部指标。now 为本次实际写回后，five 为继续五次真实更新后，end 为本条流的 T2 终点。两处分叉共用普通训练的同一个终点。
- [逐流均值](results/paired.csv) 先平均两个切点。[分模型汇总](results/summary.csv) 和 [配对差值](results/contrasts.csv) 再对流等权。delta 列为相对该流同一切点和时点的普通训练之差。contrasts 给出 directed 减各参照。unsafe 的单位是至少一处分叉新分跌超 1 点的流数，worst 是所有切点的最差值。
- risk 是参与重分配的训练面板，check 是独立检查面板，old 与 new 是两组开发集。四组中的 risk 后缀是无量纲上界，ce 是自然对数交叉熵，其他成绩以百分数表示。lost 是普通更新答对、干预答错的比例，won 是反向变化，分母为整组。strict_lost 使用严格正余量变非正判定。起点或终点有并列时，实际判别的变化可能与严格余量标准不同。
- [正反控制](results/signs.csv) 只对原旋转在切点作诊断，odd 为正反差的一半，even 为正反均值减普通提案。随机符号只在相同活跃平面上改变符号。它与等约束的随机重分配是两个不同对照。
- [几何检查](results/checks.csv) 储存实际接纳之前的候选统计，fallback 表明两个重分配共同退回。effective 表明主方案的权重或第一矩和原旋转确实有别。每个切点的公共字段在不同臂重复，资源和动作数不得重复计入。pilot_seconds 包含一次拟合步、教师反传及初始旋转，risk_seconds 只含试写、风险反传和恢复，total_seconds 包括额外对照求解与判定。[资源](results/resources.csv) 为共享设备上的整条流测量，含检查点后缀的重复续训。
- [判据](results/decision.json) 分开核对重分配机制、旧分增益与新分保护。不能根据其中的某一项通过而宣称整体有效。
- [补充诊断](diagnose.py) 分开列出[当步事件](results/events.csv)、[动作幅度和耗时](results/actions.csv)、[各模型的方向差](results/directions.csv)和[早晚切点差](results/thirds.csv)。事件数是重复观察的次数，同一张图可能在两个切点出现。风险和性能的均值按流等权，不能用所有事件数除以总样本量替代预案中的均值。

## 单侧旋转的求导

令弦坐标为 $x$，平面尺度为 $s=\|J_k\|_F$，令 $t=x/s$。取 $K$ 表示把平面中两个向量 $(a,b)$ 变为 $(-b,a)$。在 $|t|<2$ 内，变化量及导数为

$$
\delta=-\frac{t^2}{2}J_k+t\sqrt{1-t^2/4}\,KJ_k,\qquad
\partial_x\delta=\frac{1}{s}\left[-tJ_k+\frac{1-t^2/2}{\sqrt{1-t^2/4}}KJ_k\right].
$$

先在普通权重与第一矩上计算 v144 的原始提案。教师线性项作用于计划响应，新梯度保护作用于实际即时权重变化，因此后者先乘 [v144](../transfer_transport_v144/method_zh.md) 的坐标乘数 $s_t/a_t^h$。将两者与零点的弦导数作内积，得到要匹配的两个评分。风险导数使用原提案位置的弦导数和实际即时乘数。每个块的两列评分矩阵做薄 SVD 后投影，未对大权重矩阵求谱。零尺度平面不动。

同一块内尺度最大值小于最小值的两倍。以十度初始提案和不超过 32 个平面为例，任一保持块半径的改动均满足 $|x_k|/s_k \le 4\sqrt{32}\sin(5^\circ)<2$，因此无需逐坐标裁剪。仅固定弦线性评分，未固定真实网络损失或所有训练步的累积改动。见[风险界与曲线推导](../paper_evidence/rotation/README.md)。

## 重新训练

沿用 [v141 训练环境](../transfer_state_v141/reproduce_zh.md) 及相邻版本。保留 paper_evidence/rotation/geometry.py 与完整仓库相对路径，在独立空输出目录建立 data、external.py、resources 的上游只读链接，准备 cache 和 results。使用原服务器挂载与设备或先适配启动脚本。MODE=check、LANE=0 运行 bash start.sh 做数值检查。之后用 MODE=train、LANE 各取 0 至 3 运行同一个脚本。各队列共用原始计时，不关闭断言。运行结束后再执行复算。

语言模型沿用既有 SDPA 设置，框架仍输出滑窗提示。资源配置关闭滑窗，长度上限为 128 个词元。主指标为完整词表选择单个意图代号，不能代替开放式生成的验证。
