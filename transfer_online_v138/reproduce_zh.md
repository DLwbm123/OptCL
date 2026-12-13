# 复算及重演

## 已发布数据

进入本目录，运行以下命令。第一条只用 Python 标准库，绘图另需 NumPy 和 Matplotlib。输入是固定配置和 results 目录里的六份 pair 文件。

```bash
python3 -B analyze.py
python3 -B plot.py
```

- [逐流性能](results/paired.csv) 包含任务一旧分 initial、最终旧分 old、新分 new、遗忘 forget，即 initial 减 old。within 只允许旧组内预测，new_within 只允许新组内预测。delta 表示与同一轨迹 base 的差。准确率和变化使用百分数及百分点，交叉熵按样本平均。
- [分模型汇总](results/summary.csv) 先在同一训练起点配对，再对流等权平均。每种模型仅两条训练轨迹，各臂及检查次数不当作独立样本。wins 是旧分严格高于 base 的次数。drops 是新分低于 base 超过 1 点的次数。worst 是新分相对 base 最小变化。
- [各次旋转](results/turns.csv) 的 angle 为最终选择角度，0 代表回退。base 下的一次尝试只用于 end。margin 是负对数胜算沿所选符号的导数，必须小于等于负的 required。proxy 是软目标交叉熵对应导数。
- [候选验收](results/attempts.csv) 的 pre_count、pre_ce 是同一训练轨迹本次校正前的检查集正确数和交叉熵。校验程序逐行重判条件，检查回退、角度顺序和数值误差上界，并输出[联合判据](results/decision.json)。
- [时间和显存](results/costs.csv) 的 seconds 为整个第二任务循环时间。base 包含终点旋转，online 包含六次旋转，两者各含一次最后旋转前的开发读数。turn_seconds 为各校正用时之和，含求导、验收、数值检查。setup_seconds 是各臂共同的第一任务耗时，不能相加。peak_mib 是分支内 PyTorch 峰值分配，包含模型。并行共享显卡，不能作独占硬件基准。

## 从头运行

沿用 [v134 的只读数据、预训练权重与软件环境](../transfer_spectrum_v134/reproduce_zh.md)，不依赖其训练结果。保持兄弟版本的目录结构。data、resources、external.py 沿用 v135 的只读链接。external.py 为上游模块导入所需，本轮没有调用其优化器。建立 cache 与 results 目录，不复用其他训练的结果文件。启动器按原挂载和设备设置，换机器先适配。不要关闭断言。

先用 MODE=check 和 LANE=0 执行 bash start.sh，随后用 MODE=train 和 LANE 0 至 3 运行四个队列，共用 start_epoch。队列 0、1 分别负责两条语言流，队列 2、3 各负责同一类序的两条图像流。日志和本地资源不提交。只跳过完整且编号相符的记录，故障后从同种子重跑未完成的流，沿用原时钟。四个队列正常退出后运行复算命令。
