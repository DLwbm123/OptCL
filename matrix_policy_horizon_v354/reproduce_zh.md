# 长程记录与复算

在本目录依次执行 `python -B analyze.py` 和 `python -B figure.py`，使用 Python 3.12 及相邻目录里的 [v349 统计函数](../matrix_policy_transfer_v349/analyze.py) 和 [v350 前三段数据](../matrix_policy_history_v350/results/)。两条路径的前三段属于原有开发结果。训练从相应第三段终点继续，复算不需要下载模型。

- [计划](results/schedule.json)给出计时、预留、候选长度、选中的共同长度、先后次序和父状态。第三段后的第一条使用名称指定 v350 的状态，随后按本次分段编号恢复。[状态](results/status.json)记录每次配对前的可用时间、两条训练和评测的预计用时及真正完成的阶段。估计速度使用既有完整步数除相应训练总时长。从新增的第二对开始，若最近一次同规则实测速率更低，则按照较低数值检查能否再做一对。
- [阶段读数](results/stages.csv)中 version 与 source_id 对应[原始记录](results/sources.csv)中的版本和记录编号，slot 为合并后的显示编号。首学只有一条真实训练。主表的[均值](results/summary.csv)中 new 从第 4 段开始，switches 从第 2 段开始，entire 包含共同首学。mean 是各段整段在线回报等权均值，episode_weighted 是指定范围内已完成的所有回合等权均值。start、end 是各段首尾约 20 万步的在线回报。旧地面净下降采用各地面自己第一次训练完成时的独立评测作参照。
- [图](results/horizon.svg)上半部在每段内把相邻记录聚成约 20 万步宽的非重叠窗口，最后一窗允许较短。窗口按完整回合的结束步计数。下半部为全阶段独立回访的[三角表](results/evaluation.csv)。[分初值计数](results/initial_states.csv)不用于估计跨种子方差。图中只对初阶段共用一条线。
- [各层更新](results/layers.csv)包括策略网络和价值网络各三层。length_ratio 是写回与同状态的原始 Adam 提议的平方和之比开方。[单行输出](results/scalar_output.csv)沿用前一阶段历史因子的左侧质量，给出精确更新与 Adam 提议在相同状态下的长度比上界，并对照累计实际写入的长度比。推导见 [v350](../matrix_policy_history_v350/report_zh.md)，浮点写回与精确解分开报告。[激活诊断](results/activity.csv)只在新增阶段进行。未中心化稳定秩由双精度 Gram 矩阵的迹除最大特征值计算。它和 2,048 个关联状态上的未激活单元比例都是描述量。

[动作分布和在线回报分量](results/policy_health.csv)是观察到高摩擦阶段表现下降后的补充诊断。策略用八维对角高斯分布，记录的 $H$ 是各更新中八维微分熵之和的阶段平均，故 $\exp(H/8-\log(2\pi e)/2)$ 为跨维度、跨更新的标准差几何均值。它反映采样噪声的尺度，不度量状态覆盖。近似 KL 为 $(r-1)-\log r$ 的小批均值，$r$ 是新旧动作概率密度比。clipped 为 $|r-1|>0.2$ 的出现比例。同一批交互经历十轮更新，这个比例并非去重后环境步的比例，也不等于被裁剪后实际零梯度的比例。speed 和 control_per_step 分别为每个已完成回合步的平均前进与控制项。

运行基于[相同的资源与训练器](../matrix_policy_transfer_v349/reproduce_zh.md)、[历史约束优化器](../matrix_policy_history_v350/optimizer.py)及其第三段状态。速度估计还读取[新条件的时间记录](../matrix_policy_direction_v352/results/)。`bash start.sh` 入口依赖上游对照已经结束、初始时钟与阶段状态齐全。没有发布第三方运行资产、依赖包、模型或样本。
