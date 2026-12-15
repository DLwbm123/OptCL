# v167f　复算与训练

进入本目录运行 `python3 -B analyze.py`，仅使用标准库。脚本先核对配对身份及 [v167b](../transfer_matrix_v167b/report_zh.md)、[v167d](../transfer_matrix_v167d/report_zh.md) 两种独立方法的复跑结果，然后生成 [v167](../transfer_matrix_v167/reproduce_zh.md) 相同口径的主表、区间、判据和配对图。`counterfactual.csv` 只记录离线去均值诊断。

`mechanism.csv` 的 `progress_all` 是新增块两个修正合计的一阶相对误差。`leak` 是行间修正在公共向量上的泄漏，`row_error` 衡量公共修正的行间差异，`inner_product` 记录两修正内积绝对值除以原提议平方范数。unsplit 不要求正交。`max_current_error` 只度量历史修正对当前基的作用，no_current 不施加此约束。fresh_only 在持久矩阵上未启用历史修正，相应空统计不用于成本判断。

重跑保留同级依赖，训练环境与数据按 [v167](../transfer_matrix_v167/reproduce_zh.md) 准备。在新结果目录设置共同起始时钟并依次运行 `JOB=check bash start.sh > check.log 2>&1`、`JOB=train bash start.sh > train.log 2>&1`。T1 重新训练只增添方向统计。各分支使用相同起点及数据流，T2 不读取旧训练样本。
