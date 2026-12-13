# 复算和重演

## 从公开记录复算

本目录需要 Python、NumPy 和用于绘图的 Matplotlib。六类统计均由九份 pair 文件中的聚合量复算，不需要训练数据。校验包括留出折隔离、合成可预测目标、三因素交互和每组原点一致性。

```bash
python3 -B verify.py
python3 -B analyze.py
python3 -B bound.py
python3 -B plot.py
```

|记录|解释|
|---|---|
|[prefix.csv](results/prefix.csv)|前缀旋转修正量总和、参数差、差值反馈、相干度、Adam 切点代数残差和各流资源。数值均在实际训练尺度下记录。|
|[trajectory.csv](results/trajectory.csv)|各干预相对 000 的参数和矩距离。projection 为对初始偏差的投影系数，cosine 为方向夹角余弦。impulse 以单次扰动为初始向量，其余以 111 切点偏移为初始向量。零向量对应的余弦按零存储，不作方向解释。|
|[states.csv](results/states.csv)|终点按状态互换得到的参数差。retain_moments 比较 111 和 100。remove_first、remove_second 分别比较 111 和 101、110。state_only 为 011 与 000 的距离，其他字段参见[推导](method_zh.md)。|
|[outcomes.csv](results/outcomes.csv)|开发准确率单位为百分数，变化量是同一时刻相对 000 的百分点，损失为每例平均交叉熵。arm 为带前导零的字符串，电子表格导入应设为文本。|
|[forecasts.csv](results/forecasts.csv) 和 [summary.csv](results/summary.csv)|不同预测目标时距、不同起点的留出误差和九条流平均。carry 直接沿用切点偏移，D 允许按训练折标量缩放。每种方法均不读取留出目标来拟合。|
|[bounds.csv](results/bounds.csv)|读取真实未来计算的事后最优投影，用于定位误差，不能当作预测表现。|

[判据](results/decision.json) 只使用预定主指标。每条流内所有时间点和分支共享模型与数据，不是独立重复。状态投影和预测的输入只有标量和小型 Gram 矩阵，不包含单个样本、权重或梯度。

## 从头执行

采用 [v139 的上游环境](../transfer_step_v139/reproduce_zh.md)，复用相邻版本的基础训练、数据划分和单步旋转函数。data、resources、external.py 指向原始上游资源。新建 cache 和空的 results 目录。原启动器绑定设备和挂载，迁移需先适配。不要关闭断言。

先令 MODE=check、LANE=0 执行 bash start.sh，在小矩阵上核实状态恢复后下一次 Adam 和 AdamW 更新的权重和矩均与原序列完全一致。再令 MODE=train，LANE 取 0、1、2、3 并发执行相同脚本。共用原始 start_epoch。每条流所有分支均正常结束后才写入一份完整结果，重试只跳过已完成流。四个队列都正常退出后运行上方复算命令。
