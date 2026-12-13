# 复核与运行

## 已有记录

从项目根目录进入本目录，用 Python 3.10 或更高版本执行以下命令。两项复算只使用标准库和同一仓库内的记录。

```bash
python -B analyze.py
python -B tables.py
```

第一条逐条核对原始模型、种子与完成步数，核对投影约束、所有有限步长代价与接受结果，生成 scores.csv、probes.csv 和 decision.json。第二条生成 [结果表](results/tables.md)。每个文件 pair-01 至 pair-10 对应一个模型和一个种子。其 scores 和 predictions 包含全部末端参数的开发分数与三种训练代理预测。文件里没有逐样本预测。probes.csv 中 old 为正端得分减负端，损失和代价均为负端减正端，正数统一指向正端更好。小于等于 1e−6 个点的旧分差不计入方向数。损失辅助结果用 1e−10 排除数值相同的项。

scores.csv 的 early_energy 是补偿向量在原保护区内的参数位移平方范数占比，在乘选定的步长前计算。若 alpha 为零，实际没有写入。no_check 使用同一方向的完整步长。prior_matched 使用早期算法自己选择的回撤比例，不应混同本次的 rollback。selection_seconds 为新方案与配套消融共同耗时，未包含 v130 和所有开发评估。peak_mib 包含同时保存配对候选以供测量的空间。memory_per_method 单位为字节，只计一套四组梯度，不含入口参数。实验为配对比较同时构造两套梯度。

## 本地数值检查和 GPU 训练

用 PyTorch、SciPy、NumPy 执行 `python -B check.py`。在 96 个随机或退化问题上，用独立的原始不等式求解器核对投影。另有 20 次张量尺度和零位移检查。这些检查不包含真实样本。

保留项目父级目录结构。训练需要同级的 transfer_pilot_v130、response_optimizer、transfer_study_v104 及 [v130 说明](../transfer_pilot_v130/reproduce_zh.md)中的数据与初始化。让工作目录内的 data 和 resources 分别指向 v130 的同名目录，无须复制。分割数据来自 [Jha 等，Kvasir-SEG: A Segmented Polyp Dataset](https://doi.org/10.1007/978-3-030-37734-2_37)，只供符合其条款的研究用途。禁用在线加载。训练命令、设备、挂载和超时见 [start.sh](start.sh)，原脚本绑定已有单卡服务器，复现到不同主机需适配环境与挂载。

在全新的工作副本中从本目录执行启动脚本。若同一实验意外中断，保留首次计时文件和已完成的 pair 文件。没有文件的轨迹从原种子起点重跑。只在五类模型各两条轨迹全部完成且返回零后，把工作目录产生的十个 pair 文件和 environment.json 放入空 results 目录复算。原始数据、模型、优化器缓存和分割图像不发布。
