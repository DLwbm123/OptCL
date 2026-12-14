# v159e　复算与训练复现

[配对协议](protocol.md) · [冻结配置](lock.json) · [比较结果](report_zh.md) · [运行环境](results/environment.json)

## 从仓库重算

保留相邻的 [v159d 确认目录](../transfer_confirm_v159d/results/)。用 Python 3.10 或更高版本在本目录执行下列命令，第一步只使用标准库，绘图另需 Matplotlib。绘图脚本在缺少适用中文字体时使用英文。

```bash
python3 -B analyze.py
python3 -B present.py
```

[分析脚本](analyze.py)核对 72 条新参照、三个同配置复演、训练步数、任务划分大小、参数组学习率和码本状态，逐条核对 v159d 既有汇总。每个类序和种子包含三个模型，每个模型新训练 Muon 和 FOGO 两条轨迹，另从同一条已有的 Adam 或 AdamW 轨迹取四个终点。因此每组有 18 个分支读数，相互之间有配对关系。四个终点分别为普通训练 base、v158c 双约束 integer_repair、v159 直接边界约束 boundary、v159d 联合求解 joint_net。预先指定主读数为 joint_net，未在这些分支中按得分重新选择。

- [逐条成绩](results/streams.csv)的 initial 是第一任务学完时的准确率。old 和 new 是第二任务结束后对前、后两组的准确率。avg 等权平均两组，forget 等于 initial 减 old，可为负数。均为百分制。每条完整开发评测中每组图像 500 张或文本 300 条。图像评测在 20 类中竞争，文本在完整词表中竞争。
- [分组汇总](results/summary.csv)中 n 是模型与类序的组合数，orders 是类序与种子对的数量。vision 先在同一类序上等权平均两个图像模型，再对 12 个值求均值和样本标准差。zero_initial 为任务一零分的记录数。语言参照出现首任务零分时仍保留所有分数，单独标注失效，避免按低遗忘量做性能排名。
- [逐对差值](results/matched.csv)与[汇总差值](results/contrasts.csv)均为 arm 减 reference。above、tied、below 分别是数值更高、持平、更低的配对数，遗忘与损失以更低为优。等值容差为 1e−8。loo_low 和 loo_high 为逐个删除一组类序后其余 11 组平均差的最小和最大值。对 joint_net 和 boundary 的五项主指标，以类序和种子对为单位有放回地重抽 12 组，20,000 次重抽共用随机种子 198765，取排好序的第 500 和 19,500 项。区间描述当前开发流的波动，不校正多重比较。
- [差值分解](results/components.csv)辅助判断均分差在旋转前是否已经存在。base_avg 加 turn_avg 等于 final_avg。旧分差由普通训练相对参照的任务一初分差 initial_gap、参照旧分降幅减普通训练降幅 base_drop_saved 及旋转增加的旧分 turn_old 相加得到。两项均严格提高、均下降、各提高一项及任一项持平的计数以同一对的旧分和新分为准。这是描述性恒等分解。参照和普通训练的学习率、状态和第一任务终点均可能不同，不能由分解推断因果。
- [组内与跨组计分](../transfer_consensus_v157/train.py)中 within 为只与同组标签竞争时的正确率，cross 表示正确类别击败所有组外竞争者的比例，完整正确为二者交集。blocked 等于 within 减完整准确率，代表组内答对但输在组外的样本占比。restricted 将语言预测限制在两组 30 个代号中，outside 统计完整预测落在这 30 个代号之外的比例。各项是诊断读数，不参与角度选择。
- [资源读数](results/resources.csv)只覆盖本次新增的 Muon 与 FOGO 训练。first_seconds 包含初始化、训练和第一任务评测，second_seconds 包括任务切换后的训练与状态核查。seconds 另含最后评测。peak_mib 为单进程 PyTorch 峰值分配，book_bytes 只计交接时码本张量的独立存储。v159d 的原始记录包括 25 个分支的选择与评估，两轮并发情况也不同，不能直接拿两轮总耗时衡量优化器效率。

## 从训练资源复跑

需在单独副本保留同级依赖、[v159d 结果与环境](../transfer_confirm_v159d/reproduce_zh.md)，按 [v134 的版本与合法资源说明](../transfer_spectrum_v134/reproduce_zh.md)准备图像和语言模型、数据与上游实现。依照 [v159 的约定](../transfer_boundary_v159/reproduce_zh.md)为本目录提供 data、resources、external.py 三个只读链接，使用全新的 results、cache 目录。仓库不分发训练数据、第三方模型和外部优化器源码。

[运行入口](start.sh)针对原服务器物理 GPU 5、挂载和环境编写。其他机器须相应替换设备、环境和资源路径。开启断言。先分别用 LANE 取 0、1、2 运行 `MODE=check LANE=0 bash start.sh` 形式的[普通终点复演](check.py)。三次均返回零且记录为 passed 后，用 LANE 取 0、1、2、3 分别运行 `MODE=train LANE=0 bash start.sh` 形式的[正式对照](train.py)。每路负责 18 条，首次复演开始的六小时限制由四路及重试共同使用。中断时保留 start_epoch 和完整记录，按原编号继续，禁止混用其他划分的记录。核实四路都返回零、结果齐全后再统一汇总。

为保证对照从任务一开始独立训练，[共用任务类](../transfer_state_v141/train.py)允许传入任务一训练函数，旧调用仍使用原实现。任务二共用原来的批次、拟合数据、裁剪和评分。两次任务各自重建优化器，FOGO 从上一任务传入码本。训练阶段检查可写矩阵的动量或双动量状态、码本、旧分类行或冻结参数保持不变。参照训练结束后共用评分函数读出，保留面板不用于更新参照。正式测试集全程封存。
