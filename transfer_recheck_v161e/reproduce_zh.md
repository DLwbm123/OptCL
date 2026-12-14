# v161e　复算与适用范围

[预设](protocol.md) · [固定参数](lock.json) · [算法](method_zh.md) · [结果](report_zh.md) · [表格](results/tables.md)

## 复算公开汇总

在本目录保留同级仓库代码，以 Python 3.10 以上版本执行下列命令。数据表及重抽只需标准库，图表使用 NumPy 和 Matplotlib，数值检查另需 PyTorch 和 SciPy。

```bash
python3 -B check.py
python3 -B analyze.py
python3 -B tables.py
python3 -B plot.py
```

[检查](check.py)对照历史锁定文件的类序编号和种子，并调用[解析算例](../transfer_backward_v161d/check.py)和[几何核对](../transfer_path_v161b/check.py)。[分析](analyze.py)验证 24 份冻结视觉 FOGO 的配置和配对身份，再重建 36 条主线已锁定的全部终点、插值、逐步验收与条件解。没有与旧类序逐条复演相同的要求。

- [汇总](results/summary.csv)、[逐流分数](results/streams.csv)、[同流外部参照](results/external.csv)、[配对差](results/effects.csv)及[逐组差值](results/paired.csv)全部使用新组次。比较 v161c 和 v161d 时读取同一次训练的 relative 和 budget 分支。每个类序先对两个视觉模型等权，再按类序与种子重抽 20,000 次。按自身第一任务初分减终点旧分计算遗忘。
- [逐位置求解](results/steps.csv)、[所有接受与拒绝](results/tests.csv)、[实际终点变化](results/edits.csv)和[分支行为](results/behavior.csv)的字段定义见 [v161d 复算说明](../transfer_backward_v161d/reproduce_zh.md)。back 只使用六项共同下降，条件解状态为 none。多位置改向 tilt 是各生成元在自身球面上的改向幅度之和，原路径的旋转角度为 degrees。A、F、独立 B 和开发变化均相对 v159d。各分支相对普通训练、v160e 的数据分别见[追回比例](results/recovery.csv)和[权衡表](results/frontier.csv)。
- [放宽 gate](results/decision.json)按批量在旧新均分上评估。[资源](results/resources.csv)覆盖同一次运行的全部控制分支和各项验收，不代表单独部署主方案的训练耗时。

## 从训练数据复跑

沿用 [v161 环境](../transfer_reserve_v161/reproduce_zh.md)和[同流冻结外部参照](../transfer_replication_v160b/train.py)。在新的隔离运行目录准备原有 data、resources 和 external.py，初始化空的结果与缓存目录，记录[起始用量](results/start.json)。公开仓库不含训练数据、预训练权重、环境和受限的外部源码。先执行 `MODE=check LANE=0 bash start.sh`，再以 `MODE=train LANE=0 bash start.sh` 启动四路，分别设置 LANE 为 0 至 3。保留所有已完成的原始汇总和首次时钟。每轮六小时，系列合计 85,000 秒上限，全部四路成功退出并核对 60 份记录后才读取成绩。
