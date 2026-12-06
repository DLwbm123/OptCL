# OptCL：门控校准与单次反向信息验证

本增量研究基于公开提交 926128aba3a3d555bd11a453b99b24f6b0734f56。将此目录放到 OptCL 根目录，与原来的 rco_noise_design 并列。它不会替换原监测器，也不是已经验证有效的新优化器。

先读 OptCL_Gate_Study_zh.md；完整逐种子结果在 evaluation_traces 中。主要结论：当前各向同性例子可用更简单的即时方向统计大幅改善，但同样规则在秩一噪声下严重失效。加快 RMS 或提高阈值则损失短窗口检测能力。

## 复现

核心研究环境：Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0，CPU。

    python -m pip install -r requirements.txt
    python -B -m unittest discover -s . -v

完整新实验会覆盖当前目录中的结果文件。若要保留本轮原始结果，应先复制目录，然后在副本执行：

    python study.py --stage check
    python study.py --stage calibrate
    python study.py --stage evaluate
    python summarize.py
    python plot_results.py

评价前冻结的协议、代码哈希及阈值分别保存在 protocol.json、frozen_thresholds.json。评价程序会检查哈希。研究中使用 512 条校准流、另 1,024 条评价流，未复用旧公开评价种子 200–231。

## 单次反向的额外信息演示

batch_projection_demo.py 额外需要 PyTorch；本次版本为 2.5.1+cpu。它验证在同一次反向中计算每样本的方向导数，无需物化 B×P 个体梯度，但会增加矩阵运算。

    python batch_projection_demo.py --output my_projection_run.json

已运行的原始 JSON 在 batch_projection_demo_result.json，说明和缩放假设在 batch_projection_notes.md。逐样本多次求导只属于验证 oracle，主算法每步一次 backward。该演示没有把批内统计接成新的门控，也没有训练模型来比较性能。

## 证据文件

- summary.csv：所有 1,672 个场景/校准范围/方法组合。
- worst_null_summary.csv：各方法在对应零假设范围中的最坏场景。
- evaluation_results.json：完整指标、区间、种子与元数据。
- evaluation_traces：76 个打包逐种子告警轨迹文件。
- math_notes.md：即时方向检验的条件、短窗口信息界和非线性归一化偏差。
- directional_monitor.py：独立实现的条件各向同性比较器。
- test_directional_monitor.py、test_study.py：10 项实现、冻结哈希和轨迹一致性检查。
- batch_projection_demo.py：读取批内方向统计的一次反向可行性演示。

所有误报区间都是逐场景的边际 Wilson 95% 区间，不是整个场景集合的同时保证。均值不变下的告警、总体方向不需要修正时的告警，以及修正对实际学习的影响必须分别报告。
