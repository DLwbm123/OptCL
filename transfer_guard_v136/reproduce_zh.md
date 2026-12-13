# 如何复算

在此目录执行 `python3 -B analyze.py`。只需 Python 标准库、本目录 results 下 16 条 pair 记录和 [v135 的公开记录](../transfer_rotation_v135/results)。程序检查原终点、角度、回退、检查集约束和谱误差界，再写出下表。

- [checks.csv](results/checks.csv) 给出各终点分数、时长及峰值显存。四个队列共享 GPU，耗时不宜解读为单独的优化器开销。
- [guard.csv](results/guard.csv) 列出每次角度尝试、检查样本数和正确数、交叉熵、两目标导数内积、乘子与数值误差。new_slope 与 proxy_slope 均未乘正的角度系数。
- [trials.csv](results/trials.csv) 是各配对和方向的评价。零角度直接计入原成绩。相同位置可复用结果。每一行对应一种统计条件。
- [paired.csv](results/paired.csv) 在同一训练轨迹先取两次配对平均。[summary.csv](results/summary.csv) 按架构或全部有效轨迹等权汇总。old、new 为相对未旋转终点的准确率变化，单位为百分点。within 为只在旧组预测时的旧分变化。contrast、vs_matched、vs_random 分别减去主方法反向、等角随机正反均值、带相同检查的随机方案。只用 safe 行进行主判定。[decision.json](results/decision.json) 按预案逐类给出结果。

## 从检查点重演

先按 [v135](../transfer_rotation_v135/reproduce_zh.md) 恢复 16 个有效端点。本目录的 data、resources 和 external.py 指向对应上游资源，创建独占 private、cache、results 目录。仅在本地受控工作副本中运行，保持断言开启。入口沿用原设备和挂载检查，迁移需要调整路径。使用相同的 start_epoch，MODE 取下列程序名，LANE 取队列号，执行 bash start.sh。

1. check 与 part 分别只用队列 0。前者验证有限差分、符号约束和谱保持，后者从混合文件按固定索引输出新任务训练子集。
2. plan 使用队列 0 至 3。只读任务一和任务二的参数、固定资源与新训练子集，生成私有旋转方案。
3. 前一步全部正常退出后 judge 使用队列 0 至 3，锁定后复核原终点、测各旋转的开发成绩并恢复。最后运行复算命令。

所有训练子集、参数和逐平面决策均留在服务器私有目录。公开记录提供逐条件统计，可复算判据，不含任何样本或模型。
