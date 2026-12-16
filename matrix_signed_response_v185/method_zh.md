# 从单步输入响应到累计响应约束

## 可计算的历史量

上一轮给定每个历史任务 $i$ 的、按迹归一化的层输入二阶矩 $C_i$，在每次任务切换后计算 $H=\sum_i C_i$ 与 $M=(I+\lambda H)^{-1}=BB^\top$。设历史任务完成并恢复验证模型时的某个共享矩阵为 $W_i$。对当前 $W$，定义

$$
R(W)=\sum_i\operatorname{tr}[(W-W_i) C_i (W-W_i)^\top],\qquad
E(W)=\sum_i(W-W_i)C_i .
$$

$R$ 衡量在任务关闭时采样的那些层输入上，当前矩阵对历史输出的改动。无需保存 $W_i$、所有 $C_i$ 或输入样本。设 $W_0$ 为当前任务入口，缓存 $E_0=E(W_0)$，则

$$
E(W)=E_0+(W-W_0)H,\qquad
R(W+D)-R(W)=2\langle E(W),D\rangle+\operatorname{tr}(DHD^\top).
$$

进入新任务时，在验证选中的位置 $W_*$，令 $E_0\leftarrow E_0+(W_*-W_0)H$，随后 $H\leftarrow H+C_*$。次序很重要。新加入的任务在自己的关闭位置误差和一阶项都恰好为零。恢复验证权重时只使用选中端点，不把之后的尝试性更新累加进历史。

## 用一个标量处理当前更新与过去位移的冲突

取 $P=GB$，$Q=E(W)B$。令 $\mathcal A$ 为由 $P$ 的短边 Gram 矩阵计算出的正定自伴谱算子。它在短边上作用，按需转置矩阵再转回，复用[已有多项式](../matrix_channels_v172/geometry.py)。把 $P$ 固定，此处只在当前一步内把 $\mathcal A$ 视为固定度量。选择

$$
\min_Y\ \frac12\langle Y,\mathcal A^{-1}Y\rangle-\langle P,Y\rangle
\quad\text{s.t.}\quad \langle Q,Y\rangle\ge 0.
$$

由于实际参数沿 $-YB^\top$ 写回，约束消除累计量中会使旧响应误差增大的线性项。由互补条件，当 $Q\ne0$ 时解为

$$
Y_0=\mathcal A P,\quad Z=\mathcal A Q,\quad
\alpha=\frac{[-\langle Q,Y_0\rangle]_+}{\langle Q,Z\rangle},\qquad
Y=Y_0+\alpha Z.
$$

$Q=0$ 时 $\alpha=0$。实现先单位化 $Q$，不改变半空间。$\mathcal A$ 只求一次，可直接复用在 $Q$ 上。没有逐步分解或内层迭代。定义 $U=Y/\max(\|Y_0\|_F,\|Y\|_F)$，零输入输出零，$D=-\eta U B^\top$。这样不会将近于完全抵消的剩余量强制放回单位长度。由驻点方程和互补条件

$$
\langle G,D\rangle =
-\eta\frac{\langle Y,\mathcal A^{-1}Y\rangle}{\max(\|Y_0\|_F,\|Y\|_F)}
\le 0.
$$

该式限分母非零。严格冲突时可以得到零步，不能由一阶下降推出新任务最终学得好。

## 从每步到完整序列

由 $B^\top (I+\lambda H) B=I$，有 $B^\top H B=(I-B^\top B)/\lambda$。因此

$$
R(W+D)-R(W)
\le \frac{\eta^2}{\lambda}\big(\|U\|_F^2-\|UB^\top\|_F^2\big)
\le \frac{\eta^2}{\lambda}.
$$

这里 $\lambda>0$ 是对实际 $H$ 的乘子。没有历史时不涉及该界。在 `signed` 中增加新任务时累计量连续不变。对每个任务实际保留的更新前缀求和，最后的 $R$ 不超过各步 $\eta_t^2/\lambda_t$ 的总和。单靠[上轮的单步约束](../matrix_total_response_v183/method_zh.md)，直接用三角不等式只能得到 $(\sum_t \eta_t/\sqrt{\lambda_t})^2$。验证时用真实选中权重重算累计量变化，容许少量浮点误差。

`reset` 在每次任务开始把 $E_0$ 置零，同一推导只控制该任务内相对入口的偏移。跨任务重复朝同一方向移动时，历史任务的总误差仍可能继续增大。它继承全部 $H$，省去跨任务的 $E_0$，可以检验保留先前的带符号运动是否值得。

界只覆盖测量位置固定的层输入。没有控制这些输入被上游层改变时产生的偏移、非线性放大、分类边界或响应与损失的对应关系。优化器使用当前共享矩阵和当前任务入口的临时副本，跨任务额外状态为每层一份 $H$ 和可选的一份 $E_0$，另有在任务内为加速乘法缓存的 $B,HB,E_0 B$ 等。未宣称对大语言模型的开销已经可接受。
