# v160b　独立复核的重算

[协议](protocol.md) · [结果](report_zh.md) · [版本与资源约定](../transfer_competition_v160/reproduce_zh.md)

在本目录保留相邻实验目录并执行以下命令。汇总只需要 Python 3.10 以上版本标准库，绘图需要 Matplotlib 和 NumPy，数值检查需要 SciPy 和 PyTorch。

```bash
python3 -B check.py
python3 -B analyze.py
python3 -B plot.py
```

[检查](check.py)核对类序种子均未被此前的迁移实验使用，并核对主方案与控制参数。36 条本轮记录在 [results](results/)，24 条新跑的视觉对照在 [references/results](references/results/)。记录编号沿用 v159e 分配，主分支编号 i 的 FOGO 文件为两倍 i，文本不占用对照计算。汇总核对编号、学习率、码本、样本量与步数，沿用 v160 的指标、配对重抽和 gate 代码。无上轮同流结果可核验，故不生成首轮复演表。新增的[跨批差值表](results/replication.csv)和[代理方向表](results/transfer.csv)分别保存开发和复核阶段。前者取主分支减相应参照，后者各项均相对 v159d。proxy_down_true_up 为压缩旧竞争损失下降但旧开发集实际竞争损失上升的轨迹数。

完整运行需[首轮环境](../transfer_competition_v160/reproduce_zh.md)、[冻结参照适配](../transfer_compare_v159e/reproduce_zh.md)和独立干净的结果目录。保留原同级项目源码、原数据、本地合法取得的模型、只读资源链接和缓存。原服务器命令形式为 `MODE=check LANE=0 bash start.sh`，检查通过后使用 `MODE=train LANE=0 bash start.sh`，令 LANE 分别取 0 至 3。四路共用 start_epoch，六小时硬限包括校验和续跑。保留已完成的整条记录，重启时使用一致的代码与数据。

首次执行四路各完成一条语言轨迹。加载视觉参照时，原工厂与 v160 的模块恰好同名，导致导入错误，尚未开始视觉训练。修复后原训练函数继续引用已加载的类统计模块，外部工厂按自身路径导入独立模块，并核对身份。原始语言记录、配置、计时和失败日志均保留，四路从各自下一个编号继续。未根据分数处理失败。Qwen 使用此前关闭滑窗的既有设置，框架仍提示 SDPA 滑窗支持情况。
