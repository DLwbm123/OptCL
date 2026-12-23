# 复算和运行边界

[预定设计](protocol_zh.md) · [配置及依赖](plan.json) · [仿真](simulation.py) · [采样与更新](control.py) · [时间选择](calibrate.py) · [阶段调度](experiment.py)

## 项目内复算

在本目录用 Python 3.12 依次执行 `python -B analyze.py` 和 `python -B figure.py`，生成[汇总](results/summary.json)和[回报曲线](results/returns.svg)。输入为已发布的方案、批次日程和分阶段聚合值。保留整数回合数、分项回报之和、诊断量及独立回访每个初值的回报，不需要复跑模拟器。每个完整回合按结束位置进入窗口，一段中被截断的回合数、已走步数另记。第一条轨迹是两种矩阵设置共同的首学，计算总耗时时只算一次。

- `blocks[].sums` 依次为累计回报、前进、动作代价、接触代价、生存步数和完整回合数。回报等于前进量加生存步数再减两种代价，按回合求均值。观测用去掉平面坐标的关节位姿、速度和截断的外力。前进速度用根节点横向坐标差除以 0.05 秒。回合在高度越出 [0.2,1.0] 时或第 1,000 步结束。位置随机扰动后归一化四元数。
- `blocks[].logs` 前五项为每个小批的策略损失、价值均方误差、平均近似 KL、比率越出裁剪区间的比例及高斯熵，再按更新次数平均。后两项为最大绝对对数标准差和最大绝对损失。近似 KL 用 $r-1-\log r$ 的均值。越出比率范围的样本也可能处在未剪切目标分支。动作代价用送入环境的高斯动作计算，控制器自身的扭矩限幅另由物理引擎执行。
- 评测不更新参数，以动作均值在单独随机源上运行，按首个完整回合计分。每次重置为同一组 16 个初始状态。重访改变仿真状态，下一训练段重新初始化，与预先规定的同步切换一致。在线训练和独立评测的数值不要混用。
- `sampled_mib` 是系统查询时观察到的进程显存最大值，存在采样间隔。`pytorch_peak_bytes` 只统计 PyTorch 分配器。不会把两者加在一起，也不把前者说成精确峰值。

## 训练环境

1. 使用支持 CUDA 的隔离环境，Python 3.12、PyTorch 2.7.1+cu128、NumPy 1.26.4 以及 [配置的 dependencies](plan.json)。[MuJoCo Warp](https://mujoco.readthedocs.io/en/latest/mjwarp/)将模型放入显存，使用 [Warp 的 PyTorch 接口](https://nvidia.github.io/warp/v1.19/user_guide/interoperability/pytorch.html)共用同一 CUDA 流。没有 CPU 物理仿真和独立环境进程。模型描述解析、核函数编译、控制和结果写入需要主机。使用 RK4、接触和约束容量每个环境 32 和 192。记录动作末采样到的最大计数。GPU 求解器、向量化时序、随机流和旧版 Gym 实现存在差异。
2. 在本目录的私有 `lib` 子目录放置[上游 Ant XML](https://github.com/openai/gym/blob/0.23.1/gym/envs/mujoco/assets/ant.xml)，文件名为 `model.xml`。用仓库内[单文件优化器](../matrix_evidence/optimizer.py)作为 `lib/optimizer.py`。不分发第三方原始资产。初始摩擦值见[原始序列](https://github.com/shibhansh/loss-of-plasticity/blob/3138c5556859e0e2918d40f113b40699b6575cfa/lop/rl/cfg/frictions)的第 0 行。与上游 [SlipperyAnt](https://github.com/shibhansh/loss-of-plasticity/blob/3138c5556859e0e2918d40f113b40699b6575cfa/lop/envs/slippery_ant.py#L66-L73) 修改默认几何体摩擦一致，对 GPU 模型更新全部继承该设置的几何体。
3. `start.sh` 固定为实验机的挂载、隔离解释器、物理卡号与硬预算。在新工作目录内顺序使用环境变量 `JOB=probe`、`JOB=test`、`JOB=run` 调用 `bash start.sh`。数值与速度检查另用初始化，不接触正式训练回报。短测第一次在对照计数器的整型与张量类型不同处中断。统一检查时的类型后重新通过，模型和优化器不变。CUDA 图逐步更新设备计数器，核对两段各 67 次普通与图更新的参数和交错位移。每段结束后保存模型和优化器状态以便恢复，绝不保存训练样本。未完成段从入口重算，所有重试共用实验最初的时钟。
4. [论文代码入口](https://github.com/shibhansh/loss-of-plasticity/blob/3138c5556859e0e2918d40f113b40699b6575cfa/lop/rl/run_ppo.py)默认给[总梯度](https://github.com/shibhansh/loss-of-plasticity/blob/3138c5556859e0e2918d40f113b40699b6575cfa/lop/algos/rl/ppo.py)设 $10^9$ 的范数上限，当前训练器的所有分支都没有加这道保护。它对正常梯度通常不触发，在异常量级下可能有影响。另作首段核查，保持原输出不变。策略的比率裁剪仍是 0.2。
5. 该次运行在第二段第一次汇总时没有通过有限数检查。首段保留状态可用 `JOB=verify` 调用同一入口，执行[只读故障定位](diagnosis_zh.md)。复算程序识别[故障记录](results/diagnosis.json)，仅汇总两个已完成的首段。不要从这个失败状态继续训练或用截断残段计算配对。
6. 本实验属于开发诊断。论文正式图 3 有更长的训练、更高的重复次数和不同的采样机制。本目录不提供可用来认定超过论文的复现值。
