# v166g　独立复算

在本目录执行 `python3 -B analyze.py`。上游依赖为 [v166e 汇总逻辑](../transfer_matrix_v166e/analysis.py) 和 [v166 指标定义](../transfer_matrix_v166/analyze.py)。所有配对的两个起点、六个内部终点及 Muon 的两次训练都在本目录的逐组 JSON 内。本次不复用以前的数据行。`origin` 区分共同的首任务与 joint 的独立首任务。Muon 的初分直接取它的第一阶段。

[输入方向与训练记录](../transfer_matrix_v166f/reproduce_zh.md) 沿用 v166f 的定义。`mechanism.json` 将 adaptive 与各分支比较，`mean_and_majority` 表示均分均值和严格胜出多数同时为正，`lower_above_zero` 指 95% 配对自助区间的下端大于零。它们不是 [性能判据](results/decision.json) 的一部分。`first.csv` 的历史大小是各个 T1 测量的字节数。共同起点的某些分支在更新中不消费这些状态，不能把测量时间理解为它们的必要开销。

static 的 T2 直接执行 [原始全量谱分配](../transfer_matrix_v166/rule.py)，配置文件的 `no_turn` 将其从历史转向中排除。它的 T1 和其他主要分支共用，谱分配权重为 1/2，额外草图不反馈到 T1 的更新。它是判断历史必要性的对照。matched 含当次 adaptive 的事后均值，不具备在线可用性。

重跑本轮需保留 [v166f 训练依赖](../transfer_matrix_v166f/reproduce_zh.md) 和 [原外部参照环境](../transfer_matrix_v165b/reproduce_zh.md)。在新的同级实验目录准备原训练数据链接、脚本和锁定配置，执行 `JOB=train bash start.sh`。环境路径及设备选择按部署环境调整，保留同流比较和训练设置。
