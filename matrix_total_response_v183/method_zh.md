# 多个历史任务怎样共享同一层的响应预算

这里只变更[v182 的可用输入方向](../matrix_exposure_v182/method_zh.md)。令 $G$ 表示当前梯度，$B B^\top=M$，$U$ 表示单位 Frobenius 范数的四次谱方向，$\eta$ 包含相对日程和 $\sqrt{mn}$。实际矩阵更新为

$$
\Delta=-\eta U(GB)B^\top .
$$

任务结束在验证选定的权重位置采集层输入 $a$，得到 $C_j=\sum aa^\top/\sum \|a\|^2$。每个任务贡献单位迹，避免输入尺度和采样位置数主导历史分配。

## 固定总响应

v182 对每个 $C_i$ 都有 $\operatorname{tr}(M C_i)\le\epsilon$，因此到第 $j$ 次交接，直接得到的总量上界是 $j\epsilon$。对 $H_j=\sum_{i=1}^j C_i$，这里重新求解

$$
\min_{M\succ 0}\ \operatorname{tr}(M)-\log\det M-n
\quad\text{s.t.}\quad\operatorname{tr}(M H_j)\le\epsilon.
$$

其唯一解是 $M_j=(I+\lambda_j H_j)^{-1}$。若 $\operatorname{tr}H_j>\epsilon$，非负标量 $\lambda_j$ 由下式唯一给出

$$
\sum_k h_k/(1+\lambda_j h_k)=\epsilon,\qquad h_k=\lambda_k(H_j).
$$

[实现](lifetime.py)复用按单位迹计算的求解器，传入 $\epsilon/\operatorname{tr}H_j$。求解器返回的对偶变量需除以 $\operatorname{tr}H_j$ 才是上式的 $\lambda_j$。每个矩阵跨任务只需一个 $H_j$，下个任务开始时据此构造 $B$。卷积使用局部输入展开，掩码激活的新分类行没有历史。

### 旧方向的许可尺度不会回升

$H_{j+1}\succeq H_j$。固定 $\lambda>0$ 时，$H(I+\lambda H)^{-1}=[I-(I+\lambda H)^{-1}]/\lambda$ 关于半正定序单调不减。对 $\lambda=0$ 直接成立。故随任务数增加，要让该矩阵的迹保持不变，乘子须单调不减。因此 $\lambda_{j+1}H_{j+1}\succeq\lambda_j H_j$，取逆得 $M_{j+1}\preceq M_j$。这一结论不需要历史矩阵可交换。

固定每个任务结束时记录的输入分布，对任一训练步都有

$$
\sum_{i\le j}\operatorname{tr}(\Delta C_i\Delta^\top)
\le\eta^2\|U(GB)\|_2^2\operatorname{tr}(M_j H_j)
\le\eta^2\epsilon.
$$

若每步更新都落在同一允许集合，$\sqrt{\operatorname{tr}(\Delta H_j\Delta^\top)}$ 是半范数。对多步求和只能直接得到 $(\sum_t\eta_t)^2\epsilon$ 的上界。方向持续一致时该界仍随训练长度放大。实验还会受上游表征漂移影响，不能把这个单步界当作终点准确率的保证。

### 为什么还需要两个对照

- 预知未来有九次交接时，可以像 `tight` 那样把每次交接上限固定为 $\epsilon/9$。按 v182 的单调性，每个历史项只会更小。第 $j$ 次交接后总量不超过 $j\epsilon/9$。这会从早期就限制可塑性，与共享总量方案的差别既有分配方式，也有早期预算大小。
- 对 v182 原始逐任务因子，用同位置的矩阵 $G$ 计算 $r=\|U(GB)B^\top\|_F$。`length` 改用 $-\eta rU(G)$。两者在同一位置的范数相同，但后者没有历史方向的响应保证。两个独立训练轨迹之后会走向不同参数点，可能触发不同的验证日程，因此这项消融检验的是完整规则，不能解释成在完全相同的梯度序列上证明了因果。

[检查](check.py)在宽、方、窄三类随机矩阵上验证九次非交换历史的总量误差、半正定序、零梯度、一阶下降和同位置等幅。原始误差见[记录](checks.json)。
