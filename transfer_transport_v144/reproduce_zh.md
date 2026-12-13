# 复算 v144

[预定判据](protocol.md) · [方程和符号](method_zh.md) · [矩阵操作](transport.py) · [训练入口](train.py)

在本目录运行 `python3 -B analyze.py` 只需要 Python 标准库，读取九份 pair 数据。运行 `python3 -B plot.py` 需要 NumPy 和 Matplotlib。数值验算 `python3 -B check.py` 需要 PyTorch，自动使用可见 CUDA 设备或 CPU。验算把真实优化器复制后输入零梯度，分别与两种假想响应比较。还在不同形状、奇数边长、极小梯度及零角度下核对奇异值、两矩更新与当前梯度保护。

训练运行沿用 [v141 环境](../transfer_state_v141/reproduce_zh.md)。在相同环境的新目录下，准备与上游相同的资源链接和空的 results、cache 文件夹。依次执行 `MODE=check LANE=0 bash start.sh` 和四个 `MODE=train` 队列，LANE 分别为 0 至 3。启动脚本绑定既有挂载及设备，需要按实际运行环境适配。保留原始计时和版本配置。各流只训练一次任务一，随后从相同权重重置任务二训练。每个实验臂独立重建 Adam 或 AdamW。

## 表格字段

- [每条流](results/paired.csv)及[均值](results/summary.csv)中的 old 和 new 是完整可见类别或全词表下的开发准确率，avg 为二者均值。inside 只在相应任务内部选择。delta 相对同流基础训练。early、middle、end 是三个时点的可训练持久矩阵到任务入口的距离，drift_ratio 是末端相对基础训练的距离比。one_state_mib 是一份单精度受控矩阵快照大小。
- [数值核对](results/controls.csv)中的 worst 是当前任务的最大写入线性内积。score 为用目标平面计算的累计计划变化，teacher 和欧氏目标量纲不同。written_relative、planned_relative 与 moment_relative 是总平方能量之比的平方根。plan_rounding 是按联合写入计算的实际释放量与目标修正的相对误差，write 的这个字段是假如联合写入的校验。step 沿用原实现，只报告共同字段。
- [历史传播](results/history.csv)及[中位数](results/medians.csv)使用三种写入第一矩的实验臂。immediate 是每步实际权重修正直接相加的范数。total 是将每步第一矩修正按衰减传播，再按各步实际第二矩缩放并累加后的范数。feedback 是使用该臂梯度但不修正第一矩的假想路径与普通路径之差。gap 为真实权重相对普通路径的距离。propagation 是 total 除以 immediate，feedback_ratio 为 feedback 除以 total。actual_cos 比较总传播和实际差，feedback_cos 比较总传播和反馈。rel_rounding 衡量分解剩余项相对实际差的大小。
- [判定](results/decision.json) 同时保留主方案与全部消融。一次运行中的样本、优化步和同种子多个分支不作为独立复现。耗时含诊断与同卡调度，不是单任务独占测试。
