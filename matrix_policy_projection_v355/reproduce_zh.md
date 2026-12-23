# 如何复算

在本目录用 Python 3.12 先执行 `python -B analyze.py` 再执行 `python -B figure.py`。结果只依赖本目录、[前两组程序和记录](../matrix_policy_horizon_v354/)、[前三段数据](../matrix_policy_history_v350/results/)及[原统计函数](../matrix_policy_transfer_v349/analyze.py)。不需要额外的物理引擎或训练状态即可复算。

- [记录来源](results/sources.csv)中的 version 与 source 给出实验目录版本及 run 的原序号。首段只生成一次，三组各自的第一行指向同一次训练。第 2、3 段在 v350 里完成。只有来源为 355 的条目是这次新增的训练。
- [阶段](results/stages.csv)按完整回合结束位置计算首 200,704 步、整段和末 200,704 步的回报。前 3 段均不进入主比较。[每阶段差值](results/transitions.csv)及[各区间差值](results/differences.csv)按 rule 减 against。主指标为 new 行的 mean，即第 4 至 10 段等权。higher 是整段严格更高的阶段数。episode_weighted 合并所选阶段内所有完整回合。observed 指 4 至 5 段，later 指 7 至 10 段，switches 从第 2 段起，entire 含首段。
- [汇总](results/summary.csv)中 evaluation 表示当前区间内各段结束时在刚学地面独立评测的均值。old_initial、old_final、old_drop、acquisition、current 和 terminal 总是从第 1 段算到区间终点。old_initial 是此前各地面刚学完时的平均分，old_final 是最终回访这些地面的平均分，old_drop 是两者之差。acquisition 是各地面首次学完的等权均值。current 为区间终点刚学的地面，terminal 是在当时所有已见地面的等权回访。[回访记录](results/evaluation.csv)按 stage 为训练完成阶段、test 为评测地面。
- [层统计](results/layers.csv)中 0 至 2 为策略网络，3 至 5 为价值网络。fraction 是无半空间限制时的候选落到梯度上升侧的比例。tuned 不执行投影，记录的 fraction 为零。active 是有历史几何的实际更新次数。length_ratio 和 change_ratio 分别是实际写回长度与改变量相对 Adam 提议长度的比值，按整个阶段平方和开方。[合并干预](results/interventions.csv)先对第 4 到 10 段的投影次数、写回平方和与提议平方和分别求和，再计算比例。positive_proposal 和 positive_actual 是正梯度内积之和除以各次梯度范数与提议范数乘积的总和。value_output 已含在 value 内，不能再次相加。[ReLU 统计](results/activity.csv)与前两组在相同位置记录。

[动作分布和在线回报分量](results/policy_health.csv)是观察到高摩擦阶段表现下降后的补充诊断。策略用八维对角高斯分布，记录的 $H$ 是各更新中八维微分熵之和的阶段平均，故 $\exp(H/8-\log(2\pi e)/2)$ 为跨维度、跨更新的标准差几何均值。它反映采样噪声的尺度，不度量状态覆盖。近似 KL 为 $(r-1)-\log r$ 的小批均值，$r$ 是新旧动作概率密度比。clipped 为 $|r-1|>0.2$ 的出现比例。同一批交互经历十轮更新，这个比例并非去重后环境步的比例，也不等于被裁剪后实际零梯度的比例。speed 和 control_per_step 分别为每个已完成回合步的平均前进与控制项。

[预算检查](budget.py)仅使用前序计时、退出状态、初始时钟和恢复文件。启动条件同时见[计划](results/schedule.json)和[逐段检查](results/status.json)。服务器执行入口为 `bash start.sh`。需要在上述各组所在目录的同级位置，使用与前两组相同的环境和模型。阶段训练函数沿用 v354，切换时只加载自身的参数与优化器状态。只投影阶段没有历史因子进入更新。原始第三方资产与服务器的恢复状态未随统计发布。
