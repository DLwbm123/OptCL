# 复算与来源

在本目录依次运行 `python -B analyze.py` 与 `python -B figure.py`。需要 Python 3.12、同仓库中的 [v349 统计函数](../matrix_policy_transfer_v349/analyze.py)、[v350 记录](../matrix_policy_history_v350/results/)、[v352 程序](../matrix_policy_direction_v352/analyze.py)及相应结果。无需下载模型即可复算汇总。

[来源表](results/sources.csv)中的 version、source 分别给出记录所在的实验编号和该目录中 run 的序号。每颗种子只有一个首次学习过程。复算条目重新按种子排序，slot 仅用于连接[阶段表](results/stages.csv)与来源表。独立评测的各个初值只用于计算本次固定网络的回报。训练器内的回合按结束步归组。

- [原始配对](results/paired.csv)以 rule 减 against，start、end 为早期与末期回报，mean 为整段回报，三者都把两次换地面等权平均。terminal、old、new 是所有训练结束后的独立回访，分别表示三种地面、前两种、最后一种的平均回报。drop 为两个旧地面分别从首学到终点的净下降均值，越低越好。
- [复验](results/decisions.csv) 对第 0 行只重算选择依据，第 1 行按预先指定的两个指标逐项对照。扩展分支 turn 另列，不参与原五组排名。两种初始化与摩擦变化同时改变。两颗种子等权的数字仅供描述。
- [运行](study.py)读取前序种子 1 的首学状态，用与[原试验](../matrix_policy_history_v350/study.py)相同的网络、交互过程和优化器。训练资源和软件依赖沿用 [GPU 适配记录](../matrix_policy_transfer_v349/reproduce_zh.md)。入口为 `bash start.sh`。只有上游任务已结束、初始状态可用、同一总时钟仍够用时才允许开始。只在阶段末保存参数与优化器状态。上游第三方资产和训练状态不在公开结果内。
