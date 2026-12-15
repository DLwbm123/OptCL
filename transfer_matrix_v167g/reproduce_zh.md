# v167g　新配对的复算和训练

## 复算

在本目录运行 `python3 -B analyze.py`。只需要 Python 标准库、同级 [v167 汇总与绘图实现](../transfer_matrix_v167/reproduce_zh.md) 及仓库中的代码依赖。本轮统一使用本目录原始 JSON 内的两阶段成绩，不把任何开发组读数拼到复核组。脚本先核对 [中心计数](results/memory.csv)、逐对编号、步骤、参照学习率、首阶段与第二阶段状态，再汇总配对差与 20,000 次整对重采样区间。

- `summary.csv`、`streams.csv` 记录均值、跨配对样本标准差与原始读数。`avg` 为最终两组准确率等权均分，`af` 为各自初分减最终旧分。`old_lost`、`new_lost` 为真实组内正确率减联合准确率。
- `effects.csv`、`contrasts.csv`、`intervals.csv` 均为左侧方案减参照。`positive` 为正差，遗忘降低使用 `negative`。指标在四舍五入前逐组计算，按组等权。`decision.json` 对主候选判定，`assessments.json` 另列全部事前指定候选，不能择优替换主候选。
- `mechanism.csv` 的局部误差和方向统计详见各方法的复算说明。`seconds` 为训练循环时间，`t1_seconds` 为 T1 循环。单独的历史统计、边界冻结、评测和优化器构造未计入。外部方法与矩阵方法的 CUDA 图使用不同，不据此直接给算法做效率排名。

[逐配对绘图脚本](plot_pairs.py)读取 `effects.csv`，每点取同一类序与训练种子的旧分差和新分差。`pairs.svg` 共用坐标轴，`comparison.svg` 展示主候选和上一版方法的区间。两图均在分析末尾生成。

## 复跑

需要同级 [数值与训练依赖](../transfer_matrix_v167/reproduce_zh.md)、[v166i 对照说明](../transfer_matrix_v166i/reproduce_zh.md) 及 [v166j Adam](../transfer_matrix_v166j/reproduce_zh.md)。确认数据、缓存和 GPU 的部署配置，用空结果目录接入既有 CIFAR-100 训练集。原实验同一系列沿用首次启动时限。在本目录依次执行以下命令。

```bash
JOB=check bash start.sh > check.log 2>&1
JOB=train bash start.sh > train.log 2>&1
python3 -B audit.py
python3 -B analyze.py
```

数值检查仅在小矩阵上使用稠密求解。训练按配对原子写入，重启时保留已完成配对的原始日志，日志核验需覆盖全部完成的配对。复算使用公开计数即可，无须训练日志、数据或模型文件。
