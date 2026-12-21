# v271　用遗漏方向产生的解集控制矩阵更新

[v233](../matrix_error_v233/report_zh.md) 的固定秩压缩使所有矩阵从第三组起都调低了保护强度，旧四组最终正确率低了 8.15 点。[v237](../matrix_capacity_v237/report_zh.md) 把容量增到四倍仍未超过原始更新。这里保留 [v230](../matrix_split_v230/protocol_zh.md) 的秩、历史与强度，直接分析未压缩的矩阵子问题解可能落在什么范围，再给写回误差分配预算。

## 比较对象

每一步固定当前状态、矩阵提议 $P$、训练总梯度 $G$、半空间 $K=\{X:\langle G,X\rangle_F\le0\}$。完整历史是本轨迹各阶段已经过交错位移筛选的单阶段因子之和。它包含单个阶段内的估计偏差。记左右完整协方差为 $C_L,C_R$，截断后保留 $FF^\top,HH^\top$，原系数 $\lambda=128$。完整目标是
$$x=\arg\min_{z\in K}\tfrac12\langle z,Mz\rangle-\langle P,z\rangle,
\quad Mz=z+\lambda(C_Lz+z C_R).$$

每次把旧因子 $F$ 和新因子 $J$ 合并成 $F'$。对 $[F,J,F']$ 作薄 QR，计算带符号小矩阵 $R\operatorname{diag}(I,I,-I)R^\top$ 的最小和最大特征值，分别取负部大小和正部。等价于测量 $FF^\top+JJ^\top-F'F'^\top$ 的负、正偏差，考虑正交补上的零。跨阶段和左右两侧的误差分别累加为 $e_-,e_+$。第一阶段的保留因子就是参照。该做法能识别存储舍入引起的负误差，未使用区间算术校验特征分解本身。

令 $b=1-\lambda e_-$，要求 $b>0$，定义
$$Bz=bz+\lambda[FF^\top z+z HH^\top],\qquad E=M-B.$$
则 $0\preceq E\preceq \lambda(e_-+e_+)I\preceq q B$，其中 $q=\lambda(e_-+e_+)/b$。令 $y$ 为将 $M$ 改为 $B$ 的最优解。沿用 Sylvester 低秩求逆与半空间修正，先用强度 $\lambda/b$ 再将逆作用除以 $b$ 即可。这个计算不要求完整与压缩子问题具有相同的活动集。

## 解集的球形外界

设 $d=y-x$，$\|u\|_B^2=\langle u,Bu\rangle$。两组变分不等式分别以另一解试探，相加得
$$\|d\|_B^2\le\langle d,E x\rangle.$$
由于 $K$ 为锥，$x$ 和 $y$ 各自的最优性对该解和其两倍给出 $\langle P,x\rangle=\|x\|_B^2+\|x\|_E^2$ 与 $\langle P,y\rangle=\|y\|_B^2$。又有 $\langle By,x\rangle\ge\langle P,x\rangle$，故
$$\langle B d,x\rangle\ge\|x\|_E^2,\qquad
\|d\|_B^4\le\|d\|_E^2\|x\|_E^2\le q\|d\|_B^2\langle B d,x\rangle.$$
当 $d\ne0$，有 $\langle d,By\rangle\ge(1+1/q)\|d\|_B^2$。令 $\alpha=q/(1+q)$，配方得到
$$\boxed{\|x-(1-\alpha/2)y\|_B\le\tfrac{\alpha}{2}\|y\|_B.}$$
$d=0$ 或 $q=0$ 亦成立。若仅知 $0\preceq E\preceq qB$，取 $E=0$ 和 $E=qB$ 分别给出 $y$ 和 $(1-\alpha)y$，距离恰为直径。因此球心为此放宽不确定集的最小最坏距离解。对本实验的特殊左右截断不要求两个端点都可达到。与直接使用 $q\|y\|$ 相比，上界在 $q$ 很大时仍为有限比例，且没有调低历史强度。

## 以尽量大的系数满足当步预算

实际算得 $\widetilde y$ 和非负乘子 $\nu$，令 $v$ 为前者到 $K$ 的欧氏投影，
$$a=\|Bv-P+\nu G\|_F,\quad c=\nu[-\langle G,v\rangle]_+,\quad
\rho=\|\widetilde y-v\|_F+\frac{a+\sqrt{a^2+4bc}}{2b}.$$
由强单调性及 $y$ 的变分不等式，$b\|v-y\|_F^2\le a\|v-y\|_F+c$，故 $\|\widetilde y-y\|_F\le\rho$。由锥条件得 $L=\sqrt{[\langle P,\widetilde y\rangle+\|P\|_F\rho]_+/b}\ge\|y\|_B/\sqrt b$。将球界换成 Frobenius 误差，任意 $\theta\in[1-\alpha/2,1]$ 的实际写回 $D$ 满足
$$\|D-x\|_F\le\|D-\theta\widetilde y\|_F+\theta\rho+(\theta+\alpha-1)L.$$
预留写回前相对误差 $\epsilon=0.5$，取
$$\theta=\operatorname{clip}_{[1-\alpha/2,1]}\frac{\epsilon\|P\|_F+(1-\alpha)L}{\rho+L}.$$
零提议不动。即使下端点也不满足预算时，仍保留该最坏距离最小的系数并如实记录超额，不能宣称无条件达标。这里只改变受保护步的幅度。后续梯度、压缩方向和提议会变化。界限定同状态的子问题解，不覆盖另一训练轨迹、真实损失或遗忘。

[检查](check.py)包括 720 个显式双精度系统，涵盖两次约束状态不同、退化及故意扰动求解，核对球界和写回上界。还检查矩阵尺寸变化的符号误差、165 步、5 次恢复以及前两组逐元素一致。初始接口核查发现局部核返回值少一项，已在训练前修正。刻意取 $b=0.99$ 的压力测试中最大估算界约 0.504，说明预算要实测。

## 预设

[一条开发轨迹](plan.json)。CIFAR-10 训练文件每类 4500/500，种子 73621，ResNet-18 从头训练，五组各两类，十类联合训练与评估。20 轮每组、71 步每轮、批量 128，原增强、裁剪及预热。外接 DER++ 维持 200 条缓存，回放 32、系数 0.1 与 0.5、温度 2。优化器只接收总梯度、参数、步长和阶段边界，不用正式测试。

要求前两组预测逐项对齐 v230，检查写回后相对上界最高值不超过 0.501，最大归一化上坡、舍入和局部求解误差各小于 0.001。否则只作数值诊断。对 v230 要求 AP 高至少 0.5 点、旧组提高、净下降减小，平均首学与末组最多各低 1 点。另列 v233、v237 及最差旧组。物理 GPU 7，7,100 步，新目录零起点，预计 120 MB，1 GB 前止写，单机新增严格小于 50 GB，含重试六小时。数据、步数、回放配置或数值异常先查原因。
