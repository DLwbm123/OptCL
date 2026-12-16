# 控制矩阵各行相对响应的变化

## 为什么只约束整体输出变化仍然会出错

[同一更新迁移至十类](../ten_path_transfer_v192/report_zh.md)时，旧组内部分类和原统一步幅相差仅 0.15 点，但在全十类里低 19.75 点。对旧输入的总变化设上限，仍可能让部分输出集体占优。[百类诊断](../matrix_switch_probe_v190/report_zh.md)也表明训练后把全部行长度恢复成入口值会大幅损害新组。本次只在训练中限制各行**相对响应强度**的进一步失衡，允许方向变化、所有行共同缩放、所有行增加相同分量。

以下构造应用在每个矩阵上，无须知道分类行、任务的类别列表或预先指定骨干。对隐藏层，共同平移仍会影响整个网络，因此容许这种变化只是一项待检验假设。

## 以历史输入为权重的行间差异

$W\in\mathbb R^{m\times n}$。令 $H$ 为过去每个任务按迹归一化的输入二阶矩的均值。卷积使用[通道部分迹](../matrix_channel_response_v184/method_zh.md)后沿卷积位置重复作用，即 $H_c\otimes I_k$。对这种近似，下面的等式仅针对所选几何，未声称等于完整的补丁二阶矩。设 $J=I-\mathbf 1\mathbf 1^\top/m$，$Z=JW$，$z_i$ 是其第 $i$ 行。若 $\mathbb E[xx^\top]=H$，则

$$
\frac1m\sum_j \mathbb E\big[((w_i-w_j)x)^2\big]
=z_i H z_i^\top+\frac1m\operatorname{tr}(Z H Z^\top).
$$

这由 $\sum_j z_j=0$ 直接展开。第一项刻画第 $i$ 个输出相对于平均输出的二阶强度。它和分类间隔的符号是两种量，即使不变也可能出现类别对调。

定义 $r_i(W)=\sqrt{z_i H z_i^\top+\epsilon}$，$\epsilon=10^{-12}$ 用于避免除零。在任务入口存下 $b=r(W_0)$。从变化中扣除可共同调整的增益，

$$
F(W)=\min_{a\ge0}\frac12\|r(W)-ab\|^2
=\frac12\|r(W)\|^2-\frac{(b^\top r(W))^2}{2 b^\top b},\qquad
a_*=\frac{b^\top r(W)}{b^\top b}.
$$

每个 $r_i$ 均为正，最小点在内部。由包络定理或直接求导得

$$
N=\nabla F(W)=J\,\operatorname{diag}\!\left(1-\frac{a_* b_i}{r_i}\right) ZH .
$$

对任意行共用向量 $v$，$F(W+\mathbf 1 v^\top)=F(W)$。在 $\epsilon=0$ 时，若响应强度为入口强度的正比例，$F=0$。实际的微小正数消除了零响应处的不可导，也意味着普通矩阵缩放仅近似等同于共同响应缩放。跨任务只存一份累计输入统计，每个任务临时存一个入口强度向量，无需入口权重副本。

## 原步幅下的可行方向

对当前梯度 $G$ 计算正定自伴短边谱算子 $\mathcal A$，使用原有[短边多项式](../matrix_channels_v172/geometry.py)。同一步内固定 $\mathcal A$。求

$$
\min_Y \frac12\langle Y,\mathcal A^{-1}Y\rangle-\langle G,Y\rangle
\quad \mathrm{s.t.}\quad \langle N,Y\rangle\ge0 .
$$

由于沿负方向写回，约束只去除一阶增加相对响应偏差的分量。$N=0$ 时用无约束解。其余情况由互补条件得到

$$
\alpha=\frac{[-\langle N,\mathcal A G\rangle]_+}{\langle N,\mathcal A N\rangle},\qquad
Y=\mathcal A G+\alpha\mathcal A N .
$$

当 $Y\ne0$，按原统一步幅写回 $D=-\eta Y/\|Y\|_F$。它也给出最大化 $\langle G,Y\rangle$、约束 $\langle Y,\mathcal A^{-1}Y\rangle\le1$ 且满足同一半空间时的最优方向。归一化保留方向，改变最初二次问题解的长度。精确算术下，

$$
\langle G,D\rangle=-\eta\langle Y,\mathcal A^{-1}Y\rangle/\|Y\|_F\le0,\qquad
\langle N,D\rangle\le0.
$$

零梯度或近乎完全抵消时直接用零步。具体阈值为残余范数不超过原提议的 $10^{-6}$ 或绝对值不超过 $10^{-20}$。从不按数据集改变阈值。每步多一次同一谱度量作用和一次历史矩阵右乘，用一个标量求解。为记录下面的实测二次项，实验另外对实际写回作一次右乘。没有每步 SVD。

## 可实测的任务内上界

$r_i(W)$ 是仿射函数 $(z_i H^{1/2},\sqrt{\epsilon})$ 的范数，故为凸函数。$b$ 非负，因此 $(b^\top r(W))^2$ 为凸函数。$F$ 的第一项是二次函数，对第二项使用一阶下界可得

$$
F(W+D)\le F(W)+\langle N,D\rangle
 +\frac12\operatorname{tr}[(JD)H(JD)^\top].
$$

每次任务开始时 $F=0$，只要一阶项非正，端点 $F$ 就不超过实际写回的二次项之和。实现同时记录由于浮点写回产生的正一阶余量。这个界没有控制响应的符号、上游表示漂移、一维参数、非线性传播或任务间累积偏移。输入统计对通道数仍有二次存储开销。在残余很小时强制统一步幅也可能放大噪声，须看训练分数和实际位移。

[数值核对](check.py)覆盖方程求导、共同平移、一步二次上界、零梯度、反向抵消、长边换向与卷积通道。用 [checks.json](checks.json) 记录双精度和单精度误差。
