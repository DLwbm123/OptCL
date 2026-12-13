# 复核数据与训练入口

## 从公开数值复算

在本目录依次执行前三项，前两项只使用 Python 3.10 以上版本的标准库，绘图另需 Matplotlib。

```bash
python3 -B analyze.py
python3 -B tables.py
python3 -B plot.py
```

[原始记录](results/)中每个 pair 文件是一条独立完成的优化器训练，同一模型、种子与类序对应三个文件。首任务成绩由 initial 给出。第二任务的 frames 含所有预定时点的分数及矩阵统计。actions 只在任务二终点临时改动。shape 按顺序给出被测矩阵形状，卷积展开为输出通道数乘其余维度之积。spectrum 在奇异值降序排列后取首项、四分之一、中位、四分之三和末项，向下取整。未保存可反推权重的奇异向量。统计量按矩阵分别取中位数，稳定秩为逐矩阵 C 的倒数，其汇总未必等于汇总 C 的倒数。

- [轨迹](results/trajectories.csv)中 pct 为预定百分比，index 为实际步数。无前缀的 op、fro、stable、concentration 和 top5 对应累积变化。step_ 为当前步，product_ 用缩放后的 LoRA 乘积实际变化，后者包含两个因子相互作用。单步谱只在选定的十个训练时点取样。
- [配对](results/matches.csv)保留每一个未匹配原因。[等步数](results/equal_steps.csv)不限制新分和首次旧分，只作敏感性分析。方向判断按遗忘量之差计算，越大越差。不同方法共用第一次初始化和训练样本，不强制共用第一任务结束权重。
- [轨迹内秩相关](results/within_run.csv)先在同一流中给每个指标和遗忘量排序，并列取平均秩。相关系数是这些秩的 Pearson 相关。时间进度是混杂因素。
- [干预](results/endpoints.csv)与[变化](results/effects.csv)分别为全部端点和各模型的配对平均差。判定使用未舍入数值。[检查](results/checks.csv)含写回后的逐矩阵最大相对范数误差、整条轨迹的诊断时间和峰值分配显存。这里的耗时含评估与谱分解，不是优化器计时表。
- 对 LoRA，设左矩阵为当前 B 和负入口 B 的列拼接，右矩阵为当前和入口 A 转置的列拼接。分别做薄 QR，两个三角因子乘积具有与实际差相同的非零奇异值，再乘上 LoRA 缩放。无须存整层有效矩阵。

## 从原始资源重新训练

在新副本中保留[原模型与划分依赖](../transfer_pilot_v130/reproduce_zh.md)、[预训练参照适配](../cifar100_reference_v36/adapter.py)、response_optimizer 和 transfer_study_v104。数据只需 CIFAR-100 训练文件、预训练图像权重、Qwen 和 CLINC150 训练文件。data、resources 对应 v130 同名目录，resources_v104 和 pacs_gate_v16 沿用仓库内原层次。对齐 [v16 上游环境](../pacs_gate_v16/README.md) 的工作入口和 reference 子目录，按配置指定上游提交准备[语言优化器源文件](https://github.com/CruiseResearchGroup/FOGO/blob/59a769f53c781c7ce5351551b1a4e948f6ca1619/continual_finetuning_llava/CLMoE/peft/tuners/fogo_optimizer.py)，将其原样放在当前工作目录的 external.py。沿用上游许可，不在本仓库重新分发。硬件及环境见 [environment.json](results/environment.json)。

已配好离线数据与依赖的服务器可在空运行目录执行 `bash start.sh`。其他机器需按实际设备、缓存与挂载调整[入口](start.sh)。保持断言开启并使用原配置。中断保留 start_epoch 和完整 pair 文件，失败流重启。全部 18 个文件写完且返回零后，在新副本把这些文件和 environment.json 放入空的 results 子目录。上面的复算命令可生成配对表、图与判据。

默认单进程遍历所有流即可。实际运行在同一张卡上有空余显存时，通过 AHEAD=1、2、3 预先执行第二组的独立流，分别负责 17–18、14–16、10–13。第一批辅助进程结束后，AHEAD=4 处理剩余的 9、18。各进程以相同起点计算剩余时间。辅助进程先写入独立文件，再用硬链接提交已完成的记录，主进程仅跳过已经存在且身份匹配的结果。主进程接近预先执行的编号后，未处理的编号留给主进程。只统计每个正式编号一次，不需要归档辅助硬链接。
