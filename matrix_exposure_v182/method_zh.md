# 用输入响应预算更新矩阵几何

## 记住哪些运动会改变旧层输出

令 $W\in\mathbb R^{m\times n}$，输入为列向量 $a$。卷积采用等价的局部展开。令 $C_s=\mathbb E[aa^\top]/\mathbb E\|a\|^2$ 表示第 $s$ 个任务结束时在该层收集的非中心二阶矩，分母非零。零输入不给约束。不同于仅保护均值，$\operatorname{tr}(\Delta C_s\Delta^\top)$ 同时涉及公共分量和样本间变化。没有保存任何单样本的特征。

用 $M\succ0$ 表示允许探索的输入方向。若单位方差白噪声向量乘上 $M$ 的平方根形成随机行更新，平均响应能量恰为 $\operatorname{tr}(M C_s)$。这给出了明确的几何量，不需要假设真实梯度是白噪声。对实际训练更新的保证在下文单独给出。

## 新约束下尽量保持原有几何

$M_0=I$。当前任务关闭时，用下式对原有状态 $M_-$ 作最小改变。

$$
\min_{M\succ0}\quad
\operatorname{tr}(M_-^{-1}M)-\log\det(M_-^{-1}M)-n,\qquad
\operatorname{tr}(M C_s)\le\epsilon.
$$

目标等于两个零均值高斯分布间 KL 散度的两倍，第一分布协方差为 $M$，第二个为 $M_-$。负对数行列式在正定域上严格凸。取充分小的正定标量阵可得严格可行点。对称矩阵驻点方程与互补松弛给出

$$
M_+=(M_-^{-1}+\lambda_s C_s)^{-1},\quad
\lambda_s\ge0,\quad \lambda_s(\operatorname{tr}(M_+ C_s)-\epsilon)=0 .
$$

写 $M_-=B B^\top$。对 $B^\top C_s B=Q\operatorname{diag}(h_j)Q^\top$ 在任务结束时分解一次。若 $\sum_j h_j\le\epsilon$，不改变状态。否则在区间 $[0,n/\epsilon]$ 求解

$$
\sum_j\frac{h_j}{1+\lambda_s h_j}=\epsilon,\qquad
B_+=B Q\operatorname{diag}((1+\lambda_s h_j)^{-1/2})Q^\top .
$$

左端严格递减，右端点的函数值不超过 $\epsilon$。实现只对特征值向量二分，不在每个训练步做分解。$M_+\preceq M_-$，因此对所有已经约束过的旧矩阵 $C_i$，$\operatorname{tr}(M_+ C_i)\le\operatorname{tr}(M_- C_i)$。无需逐个保存 $C_i$。相同的已满足约束再次出现时不会继续压缩。精确算术下，任何时刻都保留一份 $n\times n$ 的因子和所有过往约束的上界。连续任务之间不需要保存历史梯度、样本或过去模型。

## 在这个空间产生更新

当前任务内 $B$ 固定。使用 $H=GB$，其中 $G$ 为本次训练梯度。将 $H$ 按短边在前，记 $p=\min(m,n)$。在转置坐标一致的前提下，取

$$
Y=\arg\min_Z\left\{-\langle H,Z\rangle+\tfrac12\|Z\|_F^2+
\frac{p}{4\|H\|_F^2}\|ZZ^\top\|_F^2\right\}.
$$

非零 $H$ 时一阶条件为 $Y+(p/\|H\|_F^2)YY^\top Y=H$。奇异方向与 $H$ 对齐，响应为 $w(x)+xw(x)^3=1$ 的正根乘以对应奇异值，$x=p\sigma^2/\|H\|_F^2$。使用[已有的正定多项式近似](../matrix_channels_v172/geometry.py)。将 $Y$ 还原为原始矩阵形状，再写回

$$
U=Y/\|Y\|_F,\qquad \Delta=-\rho\sqrt{mn}\, U B^\top.
$$

零输入梯度返回零。归一化放在乘 $B^\top$ **之前**，因而真实步长也会调整。非零梯度的一阶项满足 $\langle G,\Delta\rangle=-\rho\sqrt{mn}\langle H,U\rangle<0$。由于 $M\preceq I$，实际步幅不超过同一基础步幅。对每个先前收集的 $C_i$，

$$
\operatorname{tr}(\Delta C_i\Delta^\top)
\le \rho^2 mn \|U\|_2^2\operatorname{tr}(M C_i)
\le \rho^2 mn \|U\|_2^2\epsilon.
$$

这里的结论是单步、该层、固定历史输入上的绝对上界。不能解释为真实更新将任意旧任务的损失减少 97%，也没有控制前面各层造成的输入变化或多步累积漂移。只要采用相同的矩阵布局就可求解，测量输入的接口仍要针对算子提供。当前代码支持普通线性层与非分组二维卷积。全矩阵状态为每块 $n^2$ 个标量，分解成本随输入维度呈三次增长。没有验证大模型扩展性。

## 与已有方法的关系

[OWM](https://arxiv.org/pdf/1810.01256#page=11) 已用输入空间投影及类似递推最小二乘的状态。[GPM](https://arxiv.org/abs/2103.09762) 与 [SGP](https://arxiv.org/abs/2302.01386) 已研究保护子空间与非均匀缩放。这里要验证的是历史输入响应的逐任务上限、由互补条件求出的增量和四次矩阵几何能否共同改善实际学习。公式与已有方法有联系，数学可解性与创新性需要分别判断。

[数值检查](check.py)使用合成矩阵检查多个连续约束、最优性方程、转置方向和一阶下降，用小型卷积网络检查测量不改写模型状态或训练随机流。原始数值见[记录](checks.json)。
