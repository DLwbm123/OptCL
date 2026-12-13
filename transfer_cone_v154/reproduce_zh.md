# 复算与数据隔离

在本目录运行下面的命令。第一项只需 Python 标准库和九份聚合 JSON。第二项使用 Matplotlib。最后一项使用 NumPy 和 PyTorch 进行穷举对照、退化处理及有限旋转的检查。

```bash
python3 -B analyze.py
python3 -B plot.py
python3 -B check.py
```

[逐折记录](results/folds.csv)、[逐流表](results/paired.csv)和[汇总](results/summary.csv)有 offline 标志。False 表示候选方向只使用新任务输入、已有参数和旧答案索引，True 表示该方向使用了另外一半旧开发集中的独立输入，不能计入无旧样本方法的结果。新开发集两折相同，分析程序核对实际候选的两折新分与检查分数。每折旧输入评估数量为图像 250 或文本 150。所有配置先在同流内对折均值，再等权汇总。

- old、new、check 对应旧开发集、新开发集和新任务独立面板。within 为只在本组判别。cross 为组内合格但在两组联合时失败的比例，rest 是联合候选内正确但在全词表失败的比例。ce 为完整交叉熵。lost、won 以整组样本数量为分母。delta 为同流相对普通训练的变化，准确率变化单位为百分点。
- [配对差](results/contrasts.csv)取 arm 减 minus。对交叉熵，negative 表示改善。[上界记录](results/bounds.csv)的 proxy 来自新输入，soft 和 label 均为离线诊断。lower 是所选离散解的较小归一化下降比例，upper 是离散最优值的上界。cos_new 和 cos_proxy 为该旧目标梯度相对新目标与实际旧代理的余弦。proxy 的 fold 为 −1，说明两折共用。
- [写回记录](results/actions.csv)的 native 是拟合梯度内积，linear_old 和 linear_new 是带负号的预测下降。accepted 记录是否最终采用。记录的 actual 是实际浮点权重差的范数。若被拒绝，程序在评分时采用普通终点。原旋转由原完整教师决定，另以本轮的新旧目标分析其改动。[运行记录](results/timing.csv)和[约定判定](results/decision.json)另列。

训练依赖 [v148 约定的环境与数据](../transfer_balance_v148/reproduce_zh.md)、[v150 的离散平面代价](../transfer_pressure_v150/budget.py)和本目录的脚本。准备同级独立输出目录和只读资源链接。MODE=check、LANE=0 以 bash start.sh 启动验证，再用 MODE=train 和 0 至 3 四个 LANE 运行同一脚本。训练结束后即删除优化器实例，正式候选先行固定。离线方向和样本不保存，不参与任何后续训练。
