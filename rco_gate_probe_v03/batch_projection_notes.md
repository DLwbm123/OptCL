# 同一次反向中的批内方向统计：可行性说明

本说明和 `batch_projection_demo.py` 只验证信息获取方式，不是新的门控性能结果，也没有训练优化器。

## 1. 资源模型必须说明白

普通优化器接口在反向结束后仅取得聚合梯度。另一种接口允许在同一次反向传播中读取各层的输入激活与输出反传梯度。这会提供更多信息，也增加计算和框架依赖。因此，“一次 backward”不等于“与普通优化器相同的计算成本”。

本演示针对两个全连接层、样本独立的 MSE 损失。外部提供的方向 M 在读入当前批次前固定，可对应已有旧动量；代码不复制 M，不保存逐参数方差，也不形成 B×P 的个体梯度张量。

## 2. 恒等式

对线性层 z_i=W x_i+b，令 delta_i 是个体损失对 z_i 的导数。该样本在外部方向 (M_W,M_b) 上的贡献为

\[
r_{i,\mathrm{layer}}=\delta_i^T M_W x_i+\delta_i^T M_b.
\]

实际反向使用批次均值损失，因此 hook 读到的是 delta_i/B。将上述收缩乘 B，再跨层求和得到 r_i。于是

\[
\frac1B\sum_i r_i=\left\langle\nabla_\theta\frac1B\sum_i\ell_i,M\right\rangle.
\]

若条件于当前参数和旧方向后，各个样本独立同分布，则均值投影的方差可以用

\[
\widehat{\operatorname{Var}}(\bar r)=\frac{1}{B(B-1)}\sum_i(r_i-\bar r)^2
\]

无偏估计。这是方差估计，不是无需假设的尾概率界，也没有自动解决连续监测的多重检验。批量大小 B=1 时无法从批内估计方差。

方向必须使用当前批次之前的状态。如果改为含当前批次梯度的新动量，不能直接沿用“条件于固定方向，各样本独立”的解释。

## 3. 实现和成本

每个 Linear 输出注册梯度 hook。hook 进行一次 grad_output @ M_W 矩阵乘法，再按样本与输入激活做内积，最后累加进长度为 B 的向量。

- 主流程一次 forward、一次 `loss.backward()`。
- 额外计算每层为 O(BP_layer)，主要是一项稠密矩阵乘法；它可能接近该层一次输入梯度乘法的工作量。
- 新增持久数值缓冲为 B 个标量。最大显式层临时张量为 B×input_features，另有若干长度 B 的向量。
- 层输入通过 detach 引用，不克隆；引用也可能延长激活生存期。
- JSON 中报告的是显式 payload 估算，不是测得的峰值内存，也不包括 Python/autograd、分配器和后端临时空间。

## 4. 正确性检查与计时

脚本用 float64 验证两项：批内投影均值等于聚合梯度与 M 的内积；每个样本的投影等于独立逐样本 autograd oracle。oracle 的 B 次求导只用于验证，主算法的反向调用数单独报告为 1。oracle 也逐个收缩，不堆叠 B×P 张量。

CPU 计时固定一个 64→128→16 的两层网络、B=32、float32、单线程；先预热 15 对，再交替执行 30 对基线与 hook 版本。计时覆盖清空梯度、前向、均值损失和一次反向，固定注册的 hook 不计入每次注册成本。没有参数更新。报告中位数、四分位范围、原始样本和耗时比。

小模型 CPU Python/hook 开销占比较高，结果不能外推到 GPU、Transformer、卷积网络或整段训练吞吐。

运行（将实际结果写入自己选择的文件）：

```bash
python batch_projection_demo.py --output batch_projection_demo_result.json
```

## 5. 适用边界

- 示例没有 dropout 或其他随机模块，确保逐样本 oracle 与批次计算是同一函数。若测试 dropout，必须复用完全相同的逐样本掩码；仅重设随机种子未必能使向量化与逐个调用产生相同掩码。验证时禁用 dropout 是更简单的选择。
- BatchNorm 训练模式、跨样本 attention 或对比损失会造成样本耦合，不能直接应用这里的个体独立方差公式。
- 非均匀样本权重、不同 reduction 或 token 平均改变缩放，不能固定盲乘 B。
- AMP/GradScaler 会缩放反传梯度，投影也需要一致地反缩放。
- DDP 需要跨设备聚合方向投影的样本数、和与平方和；未在本演示实现或计入通信。
- 卷积、共享参数多次调用、稀疏层和复杂网络需要专门实现与验证，本代码只接受全部可训练参数属于 Linear 层的两层示例。

## 6. 相关基础

BackPACK 的第一阶扩展说明了利用同一次标准反向中的信息提取批内梯度统计的可行性；这里的标量方向收缩是一个针对本项目的实现演示，不能宣称这种信息获取思想首次出现。

Felix Dangel, Frederik Kunstner, Philipp Hennig. *BackPACK: Packing More into Backprop*. ICLR 2020. §2、§2.2：https://arxiv.org/pdf/1912.10985 。

## 7. 本轮实际运行结果

环境为 PyTorch 2.5.1+cpu，CPU 单线程。float64 正确性检查中，均值恒等式绝对误差为 1.3878e-17，逐样本 oracle 最大误差为 8.3267e-17。主算法恰好调用一次 backward；8 次独立逐样本 autograd 仅用于检查。

小型 float32 计时中，基线中位数为 0.192136 ms，四分位范围 [0.182492, 0.202567] ms；hook 版本中位数 0.317187 ms，四分位范围 [0.303910, 0.339645] ms。中位数之比 1.651。这证明可以只用一次反向取得这些统计，也同时说明额外工作不是免费的。

显式 payload 估算：B 标量累积缓冲 128 bytes；最大层临时约 16,640 bytes；引用但未克隆的激活 24,576 bytes；已有外部方向 41,536 bytes。没有测量峰值内存。

下面嵌入本次原始 JSON，便于审计。再次执行得到的计时会变化。

```json
{
  "purpose": "one-backward directional variance feasibility, not a trained optimizer or calibrated detector",
  "torch_version": "2.5.1+cpu",
  "validation": {
    "dtype": "float64",
    "batch_size": 8,
    "input_dim": 7,
    "hidden_width": 11,
    "output_dim": 5,
    "main_algorithm_backward_calls": 1,
    "main_hook_layer_calls": 2,
    "oracle_autograd_calls_for_validation_only": 8,
    "mean_projection": 0.09155000620088222,
    "mean_gradient_dot_direction": 0.09155000620088223,
    "absolute_mean_identity_error": 1.3877787807814457e-17,
    "maximum_per_example_oracle_error": 8.326672684688674e-17,
    "unbiased_estimated_variance_of_batch_mean_projection": 0.0025396823027775523,
    "forms_batch_by_parameter_gradient_tensor": false,
    "checks_passed": true
  },
  "benchmark": {
    "device": "cpu",
    "torch_num_threads": 1,
    "dtype": "float32",
    "batch_size": 32,
    "input_dim": 64,
    "hidden_width": 128,
    "output_dim": 16,
    "parameter_count": 10384,
    "warmup_pairs": 15,
    "timed_pairs": 30,
    "timed_scope": "zero_grad + forward + mean MSE loss + one backward; no optimizer update",
    "hook_registration_in_timed_scope": false,
    "baseline": {
      "median_ms": 0.19213550000000001,
      "q25_ms": 0.18249150000000003,
      "q75_ms": 0.202567,
      "iqr_ms": 0.02007549999999997
    },
    "with_directional_hooks": {
      "median_ms": 0.317187,
      "q25_ms": 0.30390975,
      "q75_ms": 0.33964525,
      "iqr_ms": 0.03573550000000003
    },
    "ratio_of_median_times": 1.650850571601812,
    "median_paired_ratio": 1.671525478363037,
    "baseline_seconds_per_trial": [
      0.000203963,
      0.000231835,
      0.00019083400000000002,
      0.0002221,
      0.00024031800000000003,
      0.00022973200000000002,
      0.00018217100000000001,
      0.00020318200000000002,
      0.00017946700000000002,
      0.000202372,
      0.00019362800000000002,
      0.000232376,
      0.000193928,
      0.00019414900000000001,
      0.00018084900000000002,
      0.000191294,
      0.00018132,
      0.00019890600000000002,
      0.000180769,
      0.00020145000000000002,
      0.00018122,
      0.00019297700000000002,
      0.000179757,
      0.000202632,
      0.000180198,
      0.00018981300000000002,
      0.000183453,
      0.000189692,
      0.00018434400000000002,
      0.000190864
    ],
    "directional_seconds_per_trial": [
      0.000311804,
      0.00030985100000000004,
      0.00030380200000000004,
      0.00030800900000000004,
      0.00031700200000000004,
      0.000304233,
      0.00030293100000000004,
      0.000325074,
      0.000300667,
      0.00034272,
      0.000301649,
      0.000340226,
      0.000313997,
      0.00034280000000000004,
      0.000303071,
      0.00035081200000000004,
      0.000303081,
      0.000343752,
      0.000303341,
      0.000385003,
      0.00032896900000000003,
      0.000317372,
      0.000335899,
      0.00031105300000000005,
      0.00034094800000000004,
      0.00031752200000000004,
      0.000337903,
      0.000357733,
      0.00033611000000000003,
      0.000303742
    ],
    "memory_payload_estimates_not_measured_peak": {
      "external_existing_direction_bytes": 41536,
      "new_batch_scalar_accumulator_bytes": 128,
      "largest_explicit_hook_temporaries_bytes_approx": 16640,
      "referenced_activation_bytes_no_clone": 24576,
      "excluded": "allocator/autograd bookkeeping, backend workspaces, model parameters, gradients, existing activations; references can extend lifetimes"
    },
    "backward_calls_per_timed_iteration": 1,
    "interpretation": "illustrative small dense CPU workload only; not optimizer throughput or a model-independent cost claim"
  }
}
```

