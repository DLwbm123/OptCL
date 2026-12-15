# v167　复算和训练复现

## 复算

在仓库保留各目录相对位置，进入本目录运行 `python3 -B analyze.py`，随后运行 `python3 -B plot.py` 生成配对图。这两步只需 Python 标准库。脚本用 [v166 指标函数](../transfer_matrix_v166/analyze.py) 读取本地完整逐对 JSON，先核对配对身份、冻结设置、实际类别、起点、步数和原方法终点。外部参照来自 [v166g](../transfer_matrix_v166g/results)、[v166i](../transfer_matrix_v166i/results) 和 [v166j](../transfer_matrix_v166j/results)，同时与上轮公开四方法结果做读数核对。未用旧任务验证图像或度量结果给训练传参。

- `streams.csv`、`summary.csv` 给出逐组读数和均值、样本标准差。`t1` 是各方法自己的首任务终点，`old` 和 `new` 在最终二十类上分类，`avg` 等权，`af` 等于 `t1−old`。`old_lost` 和 `new_lost` 是对应组内分减联合分，分母为各组全部 500 张图像。
- `effects.csv` 为逐组有向差，`contrasts.csv` 汇总，`intervals.csv` 用同一组有放回配对索引重采样 20,000 次，分别取排序后的第 501 和第 19,500 个均值。`positive` 是差为正的组数，遗忘降低对应 `negative`。`both_up` 为旧分、新分均严格提高的组数。区间仅描述配对变动，没有校正多重比较。
- `decision.json` 对 FOGO 和相对 v166g 的进展分别作判断。`pair_score`、`conditional_auc` 是新增的终点诊断，既有外部参照没有保存这些量时留空。`pair_score` 与 `auroc` 都按二十类模型的两组最高分差计算，定义见[原理说明](method_zh.md)。
- `mechanism.csv` 为各分支的投影诊断。`risk_before`、`risk_after` 基于本步提议，前者含旧累计量，instant 只计本步。`cap_pressure` 在未启用的部分仍描述若启用时超过半径的比例。`progress_error` 记录相对原提议下降量的最大误差。length 只匹配长度，不要求一阶不变。`diagnostics` 记录约束前 v166g 提议的原有诊断。`action` 另记约束改动和实际累计投影。`seconds` 含研究记录开销，T1 末尾测量时间单列。

## 从头训练

沿用 [v166g 环境与共享实现](../transfer_matrix_v166g/reproduce_zh.md)、[v163 的数据与权重说明](../transfer_matrix_v163/reproduce_zh.md)。在独立父目录保留本目录名称及同级依赖，复制代码和配置，`results` 留空。在当前目录准备指向已有 CIFAR-100 数据的 `data` 链接。启动脚本继承了部署用的 GPU、缓存和目录设置，在其他机器复跑时需对应调整。先执行 `JOB=check bash start.sh > check.log 2>&1`，通过后执行 `JOB=train bash start.sh > train.log 2>&1`，最后运行上面的复算命令。训练与数值核验共享首次启动时间。逐对 JSON 原子写入，续跑时跳过已完成配对。

T1 边界缓存只用于从同一状态做方法消融。包括模型参数、低秩矩阵状态、划分标识、阶段汇总，不包含图像、样本特征或逐样本梯度。复跑 T1 可重建这些本地缓存。原实验机日志、模型、缓存、数据和上游代码不包含在公开结果中。
