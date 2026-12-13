# 复算一次联合干预的响应

[冻结设计](protocol.md) · [轨迹分支](pulse.py) · [分析](analyze.py) · [作用时距](../transfer_transport_v144/horizon_zh.md)

本目录内运行 `python3 -B analyze.py` 从九份 pair 文件生成全部 CSV 和预定判断。只依赖 Python 标准库。`python3 -B plot.py` 需要 NumPy 和 Matplotlib。`python3 -B check.py` 使用 PyTorch，与相同未来非零梯度下的两个真实优化器状态核对矩差传播。训练环境、资源链接和四队列入口见 [v144 运行方式](../transfer_transport_v144/reproduce_zh.md)。新运行要使用独立空目录并保留相邻依赖。

## 数学对照

所有臂在切点之前共享联合旋转历史。令当前动作对普通候选的即时权重修正为 $d$，实际第一矩修正为 $e$，二阶矩相同。$s_j$ 是 [v144 定义](../transfer_transport_v144/method_zh.md)的单步正乘数。未来五个梯度为零时，

$$
Z=d-\sum_{k=1}^5\beta_1^k s_{t+k}(\beta_2^k v_t)e .
$$

未来梯度均取 none 同一步的实际梯度时，式中 $\beta_2^k v_t$ 变为 none 真实二阶矩 $v_{t+k}$，得到 S。两个假想对照都由独立优化器副本再算一次，数值公式保留双精度，真实状态递推沿用单精度。若未来改为各走各的真实梯度，则实际差 Y 还包含后来的梯度差和矩反馈。

## 读表

- [controls.csv](results/controls.csv) 的 zero 比较实际零梯度副本与 Z，shared 比较 S 与 Z，copy 比较同梯度优化器副本与 S，live 比较 Y 与 Z，live_vs_shared 比较 Y 与 S，fp32 是在五步后缀关闭混合精度与 TF32 后对 Z 的误差。该项同时可能切换计算核，语言模型只是将已有的 BF16 权重提升到 FP32，不替换预训练源。TF32 设置在各流间恢复。
- [history.csv](results/history.csv) 中 joint、write、lump 的观测量均相对 none，以 Z 为参照。moment 为 joint 相对 write 的差，以 Z−d 为参照，切点权重相同，省略零差这一行。end 按各自剩余训练步数定义。对非五步的时刻，误差仅表示离同一五步目标有多远。
- 对观测量 $Y$、参照量 $Z$，length 为 $\|Y\|/\|Z\|$，cosine 为夹角余弦，projection 为 $\langle Y,Z\rangle/\|Z\|^2$，error 以参照量为分母，actual_error 以观测量为分母。分析验证向量长度、余弦、误差与投影关系。[actions.csv](results/actions.csv) 另比较同一切点下五步动作的即时写入与零步动作的即时写入，后者为参照。
- [中位数](results/medians.csv) 分模型等权展示三条或九条流。每一列独立取中位数，因此各列不能直接做代数运算。[终点分数](results/scores.csv) 与[均值](results/score_means.csv)按开发集完整分类口径给出，仅比较一次动作。所有预定判断见 [decision.json](results/decision.json)。
