# v166i　复算与训练复现

## 从仓库复算

在本目录运行 `python3 -B analyze.py`，随后运行 `python3 -B plot.py` 生成区间图。两者仅需标准库。保留同级 [v166g 原始结果](../transfer_matrix_v166g/results)、[指标定义](../transfer_matrix_v166/analyze.py) 和 [整对重采样实现](../transfer_matrix_v166e/analysis.py)。脚本先检查 24 个配对的类序、训练种子、类列表、划分、步数、学习率以及码本记录，再按各自的第一任务分数和第二任务读数重算。它对照 v166g 公开的逐组数据，防止不同分支使用错误的首任务终点。

- `streams.csv` 含 FOGO 和 v166g 原记录中 adaptive、Muon、static、joint 五个方案的逐组成绩。初分为 T1 完成时的旧十类准确率，终点旧分与新分都在已见二十类上计算。均分是两者等权均值。遗忘是各自初分减旧分，正数越小越好。
- `old_lost` 与 `new_lost` 为组内正确率减联合正确率，分母是每组全部 500 张开发图像。`old_cross` 与 `new_cross` 含原本组内就分错的情形。`auroc` 按新类最高分减旧类最高分对组别的区分能力计算，平分按一半计。
- `summary.csv` 给出各方案跨配对的均值和样本标准差。`effects.csv`、`contrasts.csv` 记录逐组有向差和汇总。`wins` 计数值为正的配对，遗忘差小于零才代表改善。`intervals.csv` 每次抽取整对，用同一组随机索引重采样 20,000 次，取排序后第 501 和第 19,500 个均值。描述性区间不校正多重比较。
- `transfer.csv` 从训练 JSON 汇总骨干中心数、两个阶段存储的码本张量字节数及边界计时。`memory.csv` 由 [日志检查程序](audit.py) 从上游的冻结与恢复日志提取两部分的中心个数。公开文件不含中心内容。`decision.json` 仅为追加 FOGO 对照的门槛检查。

## 重新训练 FOGO

同级目录需保留 [v163 运行环境](../transfer_matrix_v163/reproduce_zh.md)、[v166 公共训练入口](../transfer_matrix_v166/engine.py) 和 [v16 的参考工厂与权重说明](../pacs_gate_v16/README.md)。使用 [项目既有适配器](../cifar100_reference_v36/adapter.py) 提供的预训练图像路径。参考源位于锁定版本的 `continual_learning/domain_il_pacs`。需要其中的代码工厂及 ResNet-18 权重，不读取 PACS 图像。与上游从头训练的 CIFAR 设定和论文表格分开解释。

`lock.json` 的 `rate` 供共享矩阵模块加载，本轮 FOGO 实际学习率取自上游工厂，与 `rates` 逐组核对。

在同级空目录准备本轮代码、参数和已有 CIFAR-100 训练集链接，依次运行 `JOB=train bash start.sh > train.log 2>&1`、`python3 -B audit.py`、`python3 -B analyze.py`。保持同级依赖和训练划分。启动脚本使用原部署中的 GPU 及缓存路径，其他环境按实际位置调整。每对完整训练后原子写入，原地重启会跳过已完成配对。

两个阶段都使用当前十类分类行的视图，更新前按原实现设置任务与生成快照。T1 结束冻结中心，T2 初始化时加载 T1 的码本。T2 结束后也冻结并记录状态。训练秒数不含评估、优化器构造和单独统计的边界操作。内部方法 T2 使用固定图，外部方法采用原即时执行，跨方法耗时只描述本次实现。
