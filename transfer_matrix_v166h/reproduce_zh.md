# v166h　读数和运行方法

在本目录执行 `python3 -B analyze.py`。程序先核对每一组 T1 和 adaptive 与 [v166f](../transfer_matrix_v166f/results) 的标签、种子和终点评分，再借用 [v166e 汇总](../transfer_matrix_v166e/analysis.py) 读取 [v166c 参照](../transfer_matrix_v166c/results)。`decision.json` 为对 Muon 与 joint 的门槛。`increment.json` 为新增方向项相对 adaptive 和 static 的贡献。

`shares.csv` 按持久矩阵与新增读出矩阵分别汇总。`before`、`target`、`after` 只在份额有效时取平均，均为原生历史转向之前的量。`capped` 为原始解触及范数上限的总比例。`norm_ratio` 为改动范数与原提议范数之比。`uncapped_error` 只在实际执行正向重分配的 redirect 和 no_turn 上用于检查求解正确性，未激活和截断的步数贡献为零。原始 JSON 保留逐矩阵记录。

[训练入口](train.py) 在进程内给 [v166f 的配对流程](../transfer_matrix_v166f/runner.py) 提供新的矩阵提议。其余训练代码、数据和参数不变。复现训练需具备 [同级原训练依赖](../transfer_matrix_v166f/reproduce_zh.md)，在空的同级目录放本轮脚本与配置，挂接原始训练数据后执行 `JOB=check bash start.sh` 与 `JOB=train bash start.sh`。
