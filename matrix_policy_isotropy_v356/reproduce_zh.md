# 分叉诊断复算

本目录使用 Python 3.12，从[前一条长程轨迹](../matrix_policy_horizon_v354/results/)的指定状态开始。在本目录用 `python -B analyze.py` 读取本次记录和前序已提交的记录。复算会核对继承关系、时钟选择、实际干预的矩阵、步数、每个地面的独立回访和平均分。复算不加载训练样本或模型。方案选择、真实训练和恢复分别见 [budget.py](budget.py)、[study.py](study.py)、[start.sh](start.sh)。训练从服务器既有状态恢复，使用与 v354 相同的 GPU 依赖和物理模型。[增量实现](geometry.py)仅改变阶段开始时供矩阵求解器使用的系数，保留原始因子供后续合并。

- [来源](results/sources.csv)的规则 original 直接读取 v354 原始数据。directional 从与原轨迹相同的前缀终点继续，之后各自模拟。每条路径累计 20,000,768 步，只有新增分支的分叉后交互计入本次消耗。
- [时间选择](results/schedule.json)和[逐段检查](results/status.json)使用 v349 原始时钟。fork 是最后一个共用阶段。两条均从该阶段的同一份完整历史状态出发。新分支原始记录中的 rule 仍写 full，区别由本次的求解系数和 floors 字段标记。
- [整体比较](results/summary.csv)以 mean 为分叉后各阶段等权回报，start 和 end 为各段首末 200,704 步的等权均值，evaluation 为刚学地面的独立回报均值。online_weighted 为合并全部新增完整回合的回报。old_at_fork 与 old_final 分别指分叉当时、训练完成时在分叉以前所有地面的独立均值。old_drop 从这些地面各自首学的均值扣除 old_final。after_final 则是后来才经历的地面在第十段末的均值，current 仅为第十地面，terminal 是十个地面的最终均值。
- [总差值](results/difference.csv)与[每段差值](results/transitions.csv)均为修改版减原历史。后者 seen_old 使用每个阶段之前出现过的全部地面，计入分叉之后新学的部分。另列[逐阶段](results/stages.csv)、[逐地面](results/evaluation.csv)、[各层实际更新](results/layers.csv)、[移除的各向同性项](results/floors.csv)、[激活诊断](results/activity.csv)、[动作分布和回报分量](results/policy_health.csv)。更新长度比 retained 为整阶段实际写入位移平方和除以同状态提议平方和，再开方。

分叉在看到原轨迹的后期失效后提出。它通过控制变量检查一个具体解释，不可充当独立种子上的新方法比较。
