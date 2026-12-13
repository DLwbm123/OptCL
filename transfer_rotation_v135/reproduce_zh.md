# v135 复核

在本目录用 Python 3.10 或更高版本运行下列命令。前两项只依赖标准库，最后一项另需 NumPy 和 Matplotlib。

```bash
python3 -B analyze.py
python3 -B tables.py
python3 -B plot.py
```

输入是 results 内 18 个 pair 文件、对应的 train 确认记录、锁定配置和同仓库 [v134 原始记录](../transfer_spectrum_v134/results)。没有原始样本或权重也可复算统计。逐矩阵谱检查和端点恢复需完整训练环境，公开记录只保留逐干预的最大误差、相对距离统计及分数。

- [trials.csv](results/trials.csv) 中 sign 为 1 的是正向，−1 为所有符号反转，rep 为坐标配对编号。spectrum 是整条奇异值向量的相对误差上界，fro 是位移 Frobenius 范数相对误差。均取所有被测矩阵中最大的值。
- [paired.csv](results/paired.csv) 先在同一流内给两套旋转取平均。contrast 为正向减反向，base_delta 和 random_delta 分别为正向减原终点、正向减随机正反平均。abs_gap 则在每一对先取旧分差绝对值再平均。
- [summary.csv](results/summary.csv) 按模型汇总。eligible 仅作为 16 条流的描述汇总，主判据要求三个模型分别通过。excluded 是首次准确率为零的两条语言 FOGO。current 与 random 的单组布尔量用于对照，只有 boundary 可触发主线条件。
- [checks.csv](results/checks.csv) 中的耗时包含模型读取和各次检查，多个独立流同卡并行，不适合比较优化器效率。配对主键为 i，沿用 v134 编号。

## 重演

沿用 [v134 离线环境](../transfer_spectrum_v134/reproduce_zh.md) 和同一上游版本。在新的工作副本中，data、resources 和 external.py 链接到 v134 对应资源。建立当前用户私有的 private 目录。入口绑定原挂载与设备，换机器时先适配。保持断言开启。可用 `python -B check.py` 独立检查小矩阵。

[启动脚本](start.sh)用 MODE 指定 replay 或 audit，LANE 分别为 0 到 3。先执行四个 replay 队列，均正常返回且 18 个私有端点齐全后，再执行四个 audit 队列。两阶段共享 start_epoch，重试须沿用。replay 复用 v134 训练函数，只替换终点处理和保存逻辑。每条流只保存可训练参数，基础模型从原只读资源加载。审核不经任何优化步骤，先恢复 T1 和 T2 两处同一训练面板的梯度，再评估固定干预。重试仅跳过完整且编号正确的记录。

全部成功后把 pair、train 和 environment 的 JSON 文件放入空的 results 子目录，执行顶部复算命令。请勿提交 private、原始样本、外部优化器源码、运行缓存或日志。
