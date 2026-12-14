# v161c　复核方法

[实验预设](protocol.md) · [配置](lock.json) · [方法](method_zh.md) · [报告](report_zh.md) · [分模型表](results/tables.md)

## 从公开汇总复算

保留仓库同级目录和继承的代码。从本目录使用 Python 3.10 以上版本，表格和区间只需标准库。绘图需 NumPy 和 Matplotlib。梯度检查还需 PyTorch 与 SciPy。

```bash
python3 -B check.py
python3 -B analyze.py
python3 -B tables.py
python3 -B plot.py
```

[检查](check.py)核对与先前版本的类序编号和种子交集，并调用 [v161b 的数值检查](../transfer_path_v161b/check.py)。[分析](analyze.py)先读取独立视觉参照的训练配置及编号，再执行[共同计数、前缀与终点验收检查](../transfer_path_v161b/analyze.py)及[权衡分析](../transfer_path_v161b/tradeoff.py)。这里的同流对照全部重新计算，不要求与历史流逐条相同。统计按十二个类序与种子重抽 20,000 次，共同抽取两个视觉模型。[分差定义](../transfer_path_v161b/reproduce_zh.md)以及相对 v159d、v160e 与普通训练的分母不变。区间只作描述。没有同等旧分的参考组合时，[权衡表](results/frontier.csv)中的相应列为空。

- [逐条分数](results/streams.csv)、[分组均值](results/summary.csv)、[配对差](results/effects.csv)及[各组差值](results/paired.csv)使用未舍入数值。遗忘为各自任务一的初分减任务二完成后的旧分。组内正确率减组内正确却被其他输出抢走的比例等于统一准确率。
- [动作](results/actions.csv)、[重定向](results/edits.csv)、[逐次验收](results/tests.csv)、[逐步检查](results/steps.csv)、[行为](results/behavior.csv)记录所有改向试验与回退。A、F、B 和开发集的相对变化均以原 v159d 为起点。[对 Adam 的新分追回和旧分保留比例](results/recovery.csv)先汇总各组均值再相除，可能超出零到一。
- [外部参照](results/external.csv)为独立训练的视觉 FOGO。[资源](results/resources.csv)包括主线所有控制分支开销，没有把全体分支的计时当作单个算法耗时。

## 从原训练数据复跑

沿用 [v161 环境说明](../transfer_reserve_v161/reproduce_zh.md)和 [FOGO 入口](../transfer_replication_v160b/train.py)。在新建隔离目录准备 data、resources、external.py，创建空 results、cache，记录[实际磁盘起点](results/start.json)。公开仓库不分发数据、权重、机器配置和外部项目源码。启动脚本使用原环境目录布局且选择物理 GPU 5。用 `MODE=check LANE=0 bash start.sh` 验证，再以 `MODE=train LANE=0 bash start.sh` 启动四个独立进程，分别设置 LANE 为 0 至 3。训练脚本据清单跳过已有的完整记录。保留首次计时起点及退出状态。完成 36 条主线和 24 条视觉对照并核对四路成功退出后才查看得分。
