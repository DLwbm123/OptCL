# v166d　读数方法

在本目录运行 `python3 -B analyze.py`。只使用 Python 标准库。[公共汇总](../transfer_matrix_v166/analyze.py) 输出内部结果和同流 Muon 的逐组成绩。`decision.json` 为主比较，`decisions.json` 另外记录组合以及新增模块的独立门槛。`factors.csv` 按同一组内计算每种差值和交互作用，`intervals.csv` 给出相同配对的 20,000 次自助重采样结果，规则沿用 [v166c](../transfer_matrix_v166c/reproduce_zh.md)。

`counterfactual.csv` 仅记录本次重跑的四个内部方案，含各自原始准确率、离线组内去均值诊断、平均组间偏移和样本间波动。`triggers.csv` 记录方向检测与附加步误差。触发点按每一对的一次收缩版 T1、null 的 T2 和 both 的 T2 统计。任务一启用收缩时，必须使用 `alternative` 中的初分计算遗忘。

重跑时先准备 [v166](../transfer_matrix_v166/reproduce_zh.md) 和 [v166b](../transfer_matrix_v166b/reproduce_zh.md) 的环境及同级代码，并保留 v166c 的新配对记录。复制本轮脚本与配置到空的同级目录，按原环境挂接 CIFAR-100 训练集后执行 `JOB=train bash start.sh`。脚本在同一张卡上顺序执行，原始数据及权重不随结果发布。
