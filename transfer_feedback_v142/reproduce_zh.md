# v142　复算和运行

运行位置是本版本目录。分析只需要 Python 和 NumPy，以及同一仓库内的 v141 公开记录。先用上一轮未接触新数据的估计器核对系数，再校验逐流结果。

```bash
python3 -B freeze.py
python3 -B analyze.py
python3 -B verify.py
python3 -B tables.py
```

- [固定系数](coefficients.json) 中的向量顺序均为 D、C、M、V，见 [v141 推导](../transfer_state_v141/method_zh.md)。[预测统计](results/prediction.csv) 对每条流的[全部五步窗口](results/windows.csv)等权平均。[变化量](results/change.csv)使用同一组预测，目标和预测同时减去起点的 D，这是额外诊断。
- [状态分解](results/effects.csv) 来自起始权重、第一矩、第二矩、梯度反馈和总漂移五个向量的 Gram 矩阵。proj 为相对总漂移方向的有符号投影份额，互相抵消时可以越过 0 或 1。分母为零时不解释余弦或范数比。
- [分支指标](results/outcomes.csv) 的准确率单位为百分数，差值为相对普通训练的百分点。base、live、frozen、direct、moments_only、random 依次为普通、前缀旋转后正常训练、只保留起点权重并共用普通梯度、保留权重和矩并共用普通梯度、只保留两矩后正常训练、随机符号前缀后正常训练。普通梯度副本仅用于实验分解。
- [运行检查](results/checks.csv) 包含共同梯度副本的复现检查、旋转强度、距离、运行时间和峰值显存。分析要求九条流全部完成并使用指定的设置、序列、种子和切点。
- 训练沿用 [上游环境](../transfer_state_v141/reproduce_zh.md)，数据、预训练资源和第三方适配入口保持相同。运行前在新目录准备好只读资源链接和空的 results、cache 目录，保留相邻版本。入口为 `MODE=check LANE=0 bash start.sh`，随后对四个队列编号 0 至 3 分别以 `MODE=train LANE=编号 bash start.sh` 运行。正式统计基于原始九份 pair 文件。不要混用不同运行结果。
