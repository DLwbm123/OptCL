# 如何复核两张组合表

## 读取已完成的实验

使用 `results` 中的原始轨迹和预置清单。运行 `python -B analyze.py` 复核 36 条轨迹。程序逐一核对类序、训练步数、旧任务抽样状态、算法记忆、决策可行性和两种分类器的终点计数，重算每条轨迹的 55 个阶段与组别组合。每项结果均从未四舍五入的数据计算。运行 `python -B render.py` 从汇总 CSV 生成两套独立的 LaTeX、PDF 和 PNG。

- `summary.csv` 每行是一种组合和一种读出，`acc` 对应表中的 AP。另报 AAA、每组刚学完时的平均准确率、旧组、第十组与跨组错误。训练峰值是 PyTorch 的峰值已分配字节按 MiB 换算，包含共享数据驻留和两种读出在同一轨迹中的实际开销。它不能拆成两次独立测量。
- `paired.csv` 是按类序分层的 OptCL 减 Muon、OptCL 减 FOGO，附六条流的总体均值。`individual.csv` 保留每次运行，`stages.csv` 给出训练至第几组、在第几组上测得的实际准确率、组内准确率及跨组错误。
- 主表 `within` 含共同读出，补充表 `raw` 使用真实训练头。后者扣除构建共同读出的时间和存储。指标、配对单位和单位换算均在[启动前协议](protocol.md)中固定。表中同一指标先按显示精度四舍五入，然后对不同数值做稠密排名。
- 分析需要 Python、NumPy 与 SciPy。导出使用 ReportLab、Times New Roman 或 Liberation Serif、Poppler 的 pdftoppm。LaTeX 可以直接在载入 xcolor（table）、graphicx 和 booktabs 的文档中插入。图中编号便于区分两个读出，LaTeX 交给主文编号。

## 复现训练

沿用[正式试验的依赖结构](../cifar100_official_v56/reproduce_zh.md)。将独立工作目录的训练入口换成本目录的 `run.py`、`state.py` 与 `lock.json`，保留同一数据链接、`BASE` 和上游版本。先运行 `python -B check.py` 可在 CPU 上检查蓄水池的先后顺序、随宽度增长的回放误差和梯度，以及在线 Fisher 的两次累积。

使用[限时启动模板](../cifar100_official_v56/start.sh)并指定本次运行的截止时间。实测在 GPU 5 单进程顺序执行。首次启动继承了 85,700 秒超时，随即用 [limit.py](limit.py) 对同一进程加上原定更早的绝对截止时间。该脚本使用 Linux 的 pidfd 将限制绑定到已核验的具体进程，进程退出时即失效。直接采用限时模板复现时无需另外运行这个工具。所有完成输出连同清单放到 `results` 后再分析。
