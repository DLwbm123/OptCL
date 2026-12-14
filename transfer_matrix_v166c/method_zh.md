# v166　矩阵更新究竟重新分配了什么

[本轮复核协议](protocol.md) · [原生谱步与历史转向](../transfer_matrix_v163/method_zh.md) · [本轮算法](../transfer_matrix_v166/rule.py) · [完整更新顺序](../transfer_matrix_v166/engine.py)

## 1　同样的局部下降量可以来自不同的矩阵方向

记 $G$ 为当前梯度，$B$ 为加到参数上的基准矩阵。基准谱律对应

$$
\min_B\ \eta\langle G,B\rangle+\tfrac12\|B\|_F^2+\tfrac h4\|BB^\top\|_F^2,\qquad
h=\frac{m}{\eta^2\|G\|_F^2}.
$$

当矩阵按短边在前展开、$G=U\operatorname{diag}(g_i)V^\top$ 时，精确解 $B=-U\operatorname{diag}(b_i)V^\top$ 满足 $\eta g_i=b_i(1+h b_i^2)$。实际计算仍沿用十五次多项式近似，以下关于奇异值大小的证明先针对精确谱解。

定义 $\Psi(B)=\tfrac12\|BB^\top\|_F$。它的梯度为 $AB$，其中 $A=BB^\top/\|BB^\top\|_F$。沿该梯度的反方向走一步，再沿射线恢复相同的一阶进展，得到

$$
C=B-\rho AB,\qquad S=C\frac{\langle G,B\rangle}{\langle G,C\rangle}.
$$

第二步也可以写成在正射线 $\{sC:s>0\}$ 上满足 $\langle G,S\rangle=\langle G,B\rangle$ 的唯一解。用零梯度、分母退化和下降符号检查作保护。算法每步多算一个短边 Gram 和一次矩阵乘法，无新持久状态。这里的奇异向量只用于证明，训练不分解每步的梯度，也不迭代寻找乘子。

## 2　分配定律

令 $\lambda_i=b_i^2/\sqrt{\sum_j b_j^4}$，$w_i=g_i b_i/\sum_j g_j b_j$，$\bar\lambda=\sum_i w_i\lambda_i$。其中 $w_i$ 是第 $i$ 个谱分量在本步下降量中的份额。对每个非零分量有

$$
r_i=\frac{s_i}{b_i}=\frac{1-\rho\lambda_i}{1-\rho\bar\lambda},\qquad
w_i'=w_i r_i,\qquad \sum_i w_i'=\sum_i w_i=1 .
$$

对 $0<\rho<1$，所有 $r_i$ 为正。强度超过加权均值的分量让出一部分下降份额，弱于该均值的分量获得份额。变化程度由整个谱决定。仅有一个非零奇异值，或所有非零值相等时，分配不变。这个结论关于相同奇异基上的分量，不要求变换后大小次序仍相同，也不保证所有谱集中度指标下降。

**为什么要有等长度对照。** 令 $p_i=b_i^2/\sum_j b_j^2$。由精确解可知 $w_i$ 等于把 $p_i$ 按递增的 $1+h b_i^2$ 重新加权后归一化。因此 $\sum_i p_i\lambda_i\le\sum_i w_i\lambda_i$，差的符号也可由 $b_i^2$ 的方差直接得到。于是

$$
\frac{\|S\|_F^2}{\|B\|_F^2}=\sum_i p_i r_i^2
\ \ge\ \left(\sum_i p_i r_i\right)^2\ \ge\ 1 .
$$

谱不均匀时，保持一阶进展的代价通常是更长的一步。stretch 用 $\|S\|_F B/\|B\|_F$ 区分长度和分配。长度只在该分支自己的当前点、转向之前匹配，两个分支的后续参数和梯度会不同。多项式近似下，实际长度与一阶残差须用训练日志核实。

## 3　为什么仍可接历史转向

设 $Q$ 为历史低秩基。原解析转向写作 $X=S-tQ\Omega Q^\top S$，其中 $\Omega$ 是由当前历史漂移与 $Q^\top S$ 确定的反对称矩阵，归一化并入 $\Omega$。因为 $SG^\top$ 对称，

$$
\langle G,Q\Omega Q^\top S\rangle
=\operatorname{tr}(\Omega Q^\top SG^\top Q)=0.
$$

所以 $\langle G,X\rangle=\langle G,B\rangle$。这项恒等式只需对称性，不要求谱近似精确。转向半径仍采用 v165 的原尺度。历史二次代理只在当前点、相对 $S$ 的转向中受控。$S$ 已经改变了无历史时的优化目标，不能继续把 $X$ 称为原四次目标的联合精确极小解。

## 4　和新旧类别竞争的关系

新任务只在十个新增类别上计算交叉熵，给这十个输出同时加一个数不改变损失。因此训练梯度本身不能判定哪一个公共偏移对二十类预测正确。即使本批损失的一阶变化完全相同，沿不同输入方向写入的权重也会改变下一个样本的类别间隔和两组最大分数。谱分配提供可控制的干预，无法单凭上式推出遗忘或新分的方向。

实验同时报告组内准确率、组内正确但跨组失分、新旧最大分差的中心与 AUROC。对所有样本加同一个组间常数只会平移中心，不改变 AUROC。AUROC 的变化仍可能受样本相关的共同偏移影响，不能独立证明表征改善。fresh、free 和 stretch 分别检验哪些矩阵发挥作用、历史选向是否仍有用，以及长度变化能解释多少。
