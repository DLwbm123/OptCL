# v163　更新规则与适用范围

[实现](matrix.py) · [数据、边界与实际写回](train.py) · [数值核验](check.py)

## 谱近似与解析转向

把卷积权重按输出通道展开，必要时转置为 $m\le n$ 的矩阵。$G$ 为原协议全局裁剪后的梯度，$X$ 表示加到参数上的增量。令 $h=m/(\eta^2\|G\|_F^2)$，当前目标为

$$
F(X)=\eta\langle G,X\rangle+\tfrac12\|X\|_F^2+\tfrac h4\|XX^\top\|_F^2 .
$$

零梯度块不动。令 $w(s)$ 为 $w+sw^3=1$ 的唯一正根。用 $p=\operatorname{asinh}(3\sqrt{3s}/2)/3$ 可写成 $w=3/(3+4\sinh^2p)$。精确极小点满足 $B_*+hB_*B_*^\top B_*=-\eta G$，所以 $B_*=-\eta w(S)G$，其中 $S=h\eta^2GG^\top$。

取 $L=\min(\|S\|_\infty,\sqrt{\|S^2\|_F})$ 并加舍入余量。在 $[0,L]$ 的 8 个 Chebyshev 节点插值 $w$ 得到 $p_7$，通过倍角恒等式用四次短边方阵乘法计算 $B=-\eta p_7(S)G$。谱变换两端还各有一次长矩阵乘法。精确算术下 $GB^\top$ 对称，无需 $B$ 恰好等于 $B_*$。

令 $E=U^\top B,\ K=T+Y^\top B,\ H=U^\top Y$。取 $\Omega=(KE^\top-EK^\top)/2$、$D=\Omega E/\|\Omega E\|_F$，信号为零时跳过调整。沿 $X(t)=B-tUD$ 有

$$
\langle G,X(t)\rangle=\langle G,B\rangle,\qquad
X(t)^\top X(t)=B^\top B+t^2 D^\top D .
$$

有限步会改变奇异值。由于 $u=\langle K,D\rangle>0$，旧任务二次代理损失相对 $B$ 的差为 $-ut+vt^2/2$，其中 $v=\langle D,HD\rangle$。设 $c=\nu/(\|Y\|_2+\|T\|_F/\|B\|_F+\epsilon)$。将 $F(X(t))-F(B)$ 加到 $c$ 倍的上述差值上，所得四次函数的正极小点为

$$
a=1+cv+h\|BD^\top\|_F^2,\quad b=cu,\quad d=h\|DD^\top\|_F^2,\quad
t=\frac ba w\left(\frac{db^2}{a^3}\right).
$$

这给出 $t\le\nu\|B\|_F$。同一新批次一阶进展与局部代理的下降不能保证最终旧分或新分。在一般等进展投影分支，$D$ 改为 $K$ 在 $U^\top G$ 的 Frobenius 正交补内的单位投影。保留 $B$ 的非零一阶残差与三次代价，使用 [adjust](matrix.py) 中的导数上界一次求步长。

## 状态递推

T1 每个持久矩阵累加 $X_t(X_t^\top R)/\|X_t\|_F^2$，其中 $X_t$ 为实际写回，$R$ 是固定随机矩阵。对草图做薄 QR 得 $U$。仅在 T1 离开之前测量下一步所需的三个状态。使用同时扰动的正负梯度差估算 $Y=AU$，其中 $A$ 代表共享行曲率。每块的扰动为 $\delta UV^\top$，$V$ 是独立随机正交列，估计量为 $(G^+-G^-)V/(2\delta)$。取 $U^\top Y$ 对称部分并截掉负特征值，平面外响应只保留正特征子空间。用未扰动的旧梯度均值初始化 $T=U^\top g_{\rm old}$。

对每步实际增量 $X_t$ 执行 $T\leftarrow T+Y^\top X_t$。在固定的共享行二次模型下，$U^\top(g_{\rm old}+AX_t)$ 恰好等于更新后的 $T$。真实模型的跨层作用、列间差异、有限扰动及长期曲率变化会影响估计。两任务实验只验证一次任务切换，不验证多次合并。
