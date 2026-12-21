# v277　对实际累计的历史响应和当步训练方向同时施加约束

## 为什么另加一个半空间

[固定七类](../matrix_domain_context_v267/report_zh.md)中，卷积网络首域的成绩在学习下一域后下降。把[对偶参考延续到下一域](../matrix_dual_carry_v272/report_zh.md)也未消除这种下降。早期 [v209](../matrix_signed_metric_v209/method_zh.md) 对已经写入的位移设置方向限制，但它也改变了矩阵尺度、动量和历史估计。[v229](../matrix_stream_v229/report_zh.md) 仅软惩罚向外的位移，[v252](../matrix_radius_v252/report_zh.md) 的椭球覆盖没有历史方向的区域，学习受到影响。

这里将与 [v265](../matrix_evidence/method_zh.md) 相同的交错位移作为历史，关注在连续更新下反复积累的能量。沿用首阶段、新矩阵、向量、既有矩阵提议和逐步度量，新增一条只作用于受保护方向的限制。测试旧域保护与当前学习能否兼得。依据[累积冲突](https://openreview.net/forum?id=1t9qqEazds)和[漂移控制](https://neurips.cc/virtual/2026/poster/154677)提出问题，不假设参数响应等于旧域的损失。

## 能量与约束

令 $F,H$ 为阶段入口的历史因子，$\lambda=128$，$S(D)=\lambda(FF^\top D+DHH^\top)$，$M=I+S$。当前已写回的净位移 $D=W-W_{\rm in}$，响应能量为
$$E(D)=\langle D,S(D)\rangle=\lambda(\|F^\top D\|_F^2+\|DH\|_F^2).$$
以 $P$ 为谱提议，$G$ 为训练器给出的一次反传总梯度，$R=S(D)$。对有历史的矩阵求解
$$\min_X \tfrac12\langle X,M(X)\rangle-\langle P,X\rangle,\quad
\langle G,X\rangle\le0,\quad\langle R,X\rangle\le0.$$
零步可行，$M\succeq I$，最优解唯一。若 $X$ 是精确解，则 $E(D+X)-E(D)=2\langle R,X\rangle+E(X)\le E(X)$。若是实际写回 $d$，自入口开始求和可得
$$E(D_{\rm end})\le\sum_t E(d_t)+2\sum_t[\langle R_t,d_t\rangle]_+.$$
只用当前阶段入口作为参照，更新到下一阶段后需重新计算因子。这个界没有控制旧任务的损失，且即使没有正内积，平方和本身也可能很大。

## 两个乘子的闭式解

以单位化后的 $G,R$ 为 $a,b$，零向量取零。用原来的薄因子 Sylvester 逆作用得到 $Y=M^{-1}P, U=M^{-1}a,V=M^{-1}b$。记
$$A^2=\langle a,U\rangle,\quad B^2=\langle b,V\rangle,\quad c=\langle a,V\rangle/(AB),
\quad t=\langle a,Y\rangle/A,\quad s=\langle b,Y\rangle/B.$$
零法向量的归一化内积取零。写 $X=Y-uU/A-vV/B$。KKT 变为 $u,v\ge0$，$t-u-cv\le0$，$s-cu-v\le0$，各自互补。按下列顺序检验。

1. $t,s\le0$ 时取 $(0,0)$。
2. $t>0,s\le ct$ 时取 $(t,0)$。$s>0,t\le cs$ 时取 $(0,s)$。
3. 否则两约束都取等，$(u,v)=(t-cs,s-ct)/(1-c^2)$。若 $1-c^2\le10^{-5}$ 而前两步无法得到解，取零步并记回退。同向、反向及单侧退化的精确共线情形可由前两步处理。

## 可复核的求解误差

记实际写回为 $d$，$\rho=[\max(\langle d,a\rangle,\langle d,b\rangle)]_+$。若 $1+\langle a,b\rangle>10^{-5}$，令 $Z=d-\rho(a+b)/(1+\langle a,b\rangle)$。否则令 $Z=0$。通过对 $a,b$ 各取一次内积可知 $Z$ 可行，任一法向量为零时也成立。对任意非负乘子 $\mu,\nu$，
$$\epsilon=\|MZ-P+\mu a+\nu b\|_F,\quad k=-\mu\langle a,Z\rangle-\nu\langle b,Z\rangle.$$
令 $Y_*$ 为精确约束解。最优性给出 $\langle MY_*-P,Z-Y_*\rangle\ge0$。由 $M\succeq I$ 并用 $Y_*$ 可行，得 $\|Z-Y_*\|_F^2\le\epsilon\|Z-Y_*\|_F+k$。故
$$\|d-Y_*\|_F\le\|d-Z\|_F+\tfrac12(\epsilon+\sqrt{\epsilon^2+4k}).$$
取代码计算的两非负乘子，按 $\|P\|_F$ 归一化。此为已存度量下的后验估计，实际记录也检验证据点的浮点可行性。未覆盖历史截断、残差计算舍入和模型误差。按原显示精度记录聚合值，同时保留原始数值。

[独立检查](check.py)显式构造 Kronecker 和，枚举四类活动集，324 个双精度问题全部符合稠密解，包含同向、反向和零法向量。最大相对误差低于 $2\times10^{-15}$。另检查首阶段与原配置等价、停用、144 步和六次中途重载。

## 判定和资源

[开发流](plan.json)与 [v255](../matrix_stream_domains_v255/report_zh.md) 配对。PACS 固定七类，预训练 ResNet-18 和 DeiT-Tiny，顺序 2、种子 494101，96 像素，每批 128，每域 15 轮，依次为绘画、照片、卡通、素描。沿用原始训练器、损失、裁剪和归一化统计。首阶段命中及对偶记录须相同。训练无回放，无正式测试。优化器只读参数、总梯度、步长和阶段边界。预测不提供域号。

每个模型相对 v255 要求 AP 提高至少 0.5 点，旧三域提高，净下降和 AF 降低，首学及末域各至多低 1 点。对 FOGO 要求 AP 高至少 2 点，旧域提高，首学及末域各至多低 2.5 点。另列 v209 的差值。投影后实际正内积与可行证据点超额各须低于 0.001，误差界峰值须低于 0.01，不得触发退化回退。用逐矩阵汇总核对终点能量不超过已写回能量和累计正部之和，容许 $10^{-4}\max(1,\sum E(d_t))$ 的舍入偏差。未通过，则只作诊断。

物理 GPU 7 串行各 780 步。目录零起点，预计 120 MB，1 GB 前止写，单机新增严格小于 50 GB，含重试六小时。分区、计数、旧状态或数值异常先排查。
