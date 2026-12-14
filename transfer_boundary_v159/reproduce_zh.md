# v159　复算与复跑

[实验设置](lock.json) · [预设](protocol.md) · [方法](method_zh.md) · [运行环境](results/environment.json) · [结论](report_zh.md)

## 从已公开的流级文件重建

在本目录执行。前两条只需 Python 标准库和本仓库此前的计分定义。绘图需要 Matplotlib、NumPy，缺少中文字体时使用英文。数值校验需要 PyTorch、NumPy 以及带 HiGHS 的 SciPy。

```bash
python3 -B analyze.py
python3 -B audit.py
python3 -B plot.py
python3 -B check.py
```

[数值校验](check.py)对 36 组小问题穷举所有动作，验证实际距离、可行性和目标的上下界。额外检查奇数边长与卷积矩阵、最强竞争者切换、并列处理、边界梯度以及翻错指示量被损伤上界覆盖。数值上界不意味着每次都取到全局离散最优值。

## 复跑环境

复用 [v158c 的训练环境和同级依赖](../transfer_integer_v158c/reproduce_zh.md)。保留项目中 v135 的只读资源链接及现有语言资源。训练需要合法取得原始数据与模型，建立独立的空 results、cache 目录并在其中一个同级实验目录内保留 data、resources、external.py 这三个链接。在原环境的 GPU 5 上先执行 `MODE=check LANE=0 bash start.sh`。零退出后启动四路 `MODE=train LANE=0 bash start.sh`，分别令 LANE 为 0、1、2、3。起始时钟从首次运行开始，四路、重试与续跑共用三小时上限。全部正常退出并确认 18 条记录齐全后统一分析。不可混入其他协议下的流记录。

[训练接入](train.py)在 v158b 的选择器中使用可选的扩展回调，旧配置默认路径不变。所有对照沿用 v158c 的两个整数改进分支，语言面板 A 统一张量长度。各分支的权重从普通终点独立写回，所有决策结束后读 B、D、旧开发集并还原普通终点。整数子问题有节点和时间限制，具体可行解可能受硬件影响。

## 字段说明

- [逐流准确率](results/paired.csv)和[各组汇总](results/summary.csv)含全部 19 个动作。old、new 是完整预测正确率，avg 为二者均值，delta 以同一流的普通终点为参照。within 表示组内胜出，cross 表示胜过全部组外输出。语言模型的组外包括不属于两个意图集合的其他词元。won、lost 分别是原错后对、原对后错，占该面板全部样本的百分比。
- [边界测量](results/finite.csv)与[边界汇总](results/bounds.csv)只列普通训练、直接平均、v158c 双约束及 6 种新增分支。risk、check、new 分别表示选向 A、独立 B、新开发 D。boundary 是 Q 乘以 100，within_only、cross_only 是对应单侧上界乘以 100。Q 的数值没有准确率含义。只有 lost 是实际翻错率。旧梯度、教师和纠错下降量都在相同流内比较。
- [主方案减对照](results/contrasts.csv)按批次、模型、类序报告配对差，up、down 仅为数值升降。Q、翻错率和损失以降低为好。另列[去掉一个类序](results/leave_order_out.csv)后的均值，每次剔除该组的三个模型。只作敏感性描述，不更改预设判断。
- [每次候选](results/trials.csv)和[求解汇总](results/solver.csv)记录两个预设距离下的一阶预测、真实目标下降、离散差距与验收。不同目标的单位不同，不能跨目标比较预测绝对值。能量分支直接使用有限位移平方。feasible 表示数值复查通过，finite_pass 包含和 H 相同的可行动作，accepted_changes 仅计发生实际变化且通过的候选，最终每条只采纳一个动作。
- [迁移诊断](results/transfer.csv)各项为主方案减 H，relative_l2 是相对 H 的位移长度除以 H 自身的写回长度，teacher_retention 是实际写回后的旧教师预测收益相对 P 的比值。[放宽判据](results/decision.json)与实际取舍分别记录。[资源表](results/resources.csv)包括所有对照、锁定前和评分阶段的墙钟时间与内存。四路并行的秒数不能直接相加。

公开文件仅包含代码、协议、图表、流级和聚合读数。不导出原始样本、逐例结果、梯度、模型参数或第三方资源。
