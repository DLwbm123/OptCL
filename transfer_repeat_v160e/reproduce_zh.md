# v160e　复算和独立复核说明

[设置](lock.json) · [协议](protocol.md) · [方法](method_zh.md) · [结果](report_zh.md) · [存储起点](results/start.json)

在本目录中执行下列命令。保留同级其他版本目录。核查需要 Python 3.10 以上版本、PyTorch、SciPy 和 NumPy，统计只使用标准库，图表使用 Matplotlib 和 NumPy。

```bash
python3 -B check.py
python3 -B analyze.py
python3 -B tables.py
python3 -B plot.py
```

[数值与类序检查](check.py)核对新类序与种子和此前迁移研究中的成对设置没有重叠。使用与 v160c 相同的角度、步数和压力验收。加入一个局部梯度反转的算例，校验固定方向分支即使诊断发现反转仍保持初始生成元，重算方向分支可以改变符号。CUDA 下还检查主线与外部参照入口同时加载。原 v160c 求解器只增加可选角度分配模式、迭代次数上限与方向记录接口，原始配置的默认行为不变。

## 表格

- [完整表格](results/tables.md)逐模型列出均值、样本标准差和主分支的配对差，单列与 FOGO 和 Adam 的逐类序结果。应用户在训练期间提出的比较问题，也给出与同流普通训练的分模型配对区间。[Adam 差值图](results/paired_base.png)只列图像模型，语言基准为 AdamW。新增展示不改训练、主分支、数值门槛或读分时点。
- [原始记录](results/)中有 36 条主线的 pair 文件。编号与[24 条视觉参照](references/results/)沿用 v160b 规则，主线编号 i 对应参照编号 2i。各记录仅保存汇总计数、数值诊断和运行量。启动、依赖、材料和评估口径沿用 [v160](../transfer_competition_v160/reproduce_zh.md) 和 [v160b](../transfer_replication_v160b/reproduce_zh.md)。
- [终点汇总](results/summary.csv)、[逐组差值](results/by_order.csv)、[四批判定](results/decision.json)由原脚本计算。旧新准确率与均分为百分数，差值与遗忘为百分点。旧类组内正确率减去跨组错误占比等于完整旧分。语言部分的组外竞争还包含整个词表中的其他词。各组类序和种子等权，视觉两个模型共同重抽。[主比较](results/effects.csv)为 plain 减参照，above、tied、below 只按数值计数，both_above 表示最终旧分和新分同时高于参照的类序组数，所有比较使用未舍入值。区间使用 20,000 次配对重抽，未校正多重性。[分阶段结果](results/stages.csv)将发现与独立复核分列。
- [动作](results/actions.csv)记录相对 v159d 终点 J 的最终变化。degrees 为各步接受角度之和，attempts 在这个共享表中只指最终动作是否存在，真实尝试次数见[逐步表](results/steps.csv)的 tried。前者的求解证据为第一步，后者每行的 lower 和 gap 属于对应位置新求的方向。fixed 在后续位置做诊断性重算，不使用新解决定动作。原始记录中 fixed 动作保留初始 proof，block 中的 fresh_gain 与 fresh_gap 保存当地新解的信息。
- [逐项方向](results/slopes.csv)中的 first 和 applied 为当前梯度下首个生成元与实际使用生成元的归一化下降量，正值表示局部有利。[动作汇总](results/behavior.csv)中 multi 和 third 为至少两次和三次接受的轨迹数。first_reversal 统计后继尝试中至少一项目标的首步方向预测下降量小于 −1e−8 的次数，分母为 later_attempts。fresh_cosine 是后继时刻重算出的方向与首步方向的平均余弦。a_delta、check、new 分别在选向 A、独立 B 与新开发集上相对 J 计算。relative 为相对 J 的额外参数移动范数除以 J 的累计位移范数。无动作计零。

## 训练

复制原依赖与只读资源链接，使用新的空输出和缓存目录，保留上级工程中的其他训练代码。首先记录项目起点与时间，用 `MODE=check LANE=0 bash start.sh` 做数值校验。通过后令 LANE 分别为 0 至 3，以 `MODE=train LANE=0 bash start.sh` 形式执行四路。计算参照后重新初始化候选训练，分数不进入后续选择。完成 36 条主线和 24 条视觉参照后统一运行统计。因环境问题需要恢复时保留首次启动时间与已完成文件，所有尝试合用六小时上限。
