# v160　复算与完整复现

[设定](protocol.md) · [实现与推导](method_zh.md) · [配置](lock.json) · [结果](report_zh.md) · [环境](results/environment.json)

## 由公开记录重算

在本目录运行，保留同级的 [v159d](../transfer_confirm_v159d/results/) 和 [v159e](../transfer_compare_v159e/results/) 记录。第一项只需要 Python 3.10 或更新版本的标准库，第二项另需 NumPy 和 Matplotlib。独立数值校验需要 PyTorch、SciPy 和 NumPy，训练入口检查还需完整 GPU 训练环境。

```bash
python3 -B analyze.py
python3 -B plot.py
python3 -B check.py
```

[分析脚本](analyze.py)按类序、种子和模型绑定每条记录。普通终点与旧记录的首次成绩、旧组、新组、B 组的正确数、组内正确数、限制在已见类别内的正确数及组外预测数必须相同。H 和 J 的差异逐项记录。所有比较均使用本轮同流重算的 J。每组类序内先对模型等权平均，抽样单位为类序与种子对，不把同一类序下多个模型或同一条轨迹的多个动作视作独立样本。分别计算单模型、两个视觉模型及三个模型的汇总，最后一项用于放宽 gate。

- [复演核对](results/replay_check.csv)中的 same 为计数完全相同。H 是 integer_repair，J 为 joint_net。普通终点是 base。已知失败的 Qwen 上 FOGO 不参与本轮比较，原记录完整保留在 [v159e 的表](../transfer_compare_v159e/results/tables.md)。其他[外部参照](results/external.csv)按同一协议读取。
- [逐流记录](results/streams.csv)中 old、new、check 分别是任务二结束后的旧开发集、新开发集和独立样本 B 的准确率。initial 为第一任务结束时的旧组开发准确率，forget 为 initial 减 old。avg 为 old 和 new 的均值。within 只考虑正确任务的标签，restricted 只考虑两组所有已见代号，blocked 表示组内答对却未完整答对，stolen 进一步限定为被另一任务的标签抢走。图像中 blocked 与 stolen 相等，语言还可能被其他词抢走。outside 是两组标签以外的输出比例。won 和 lost 是相对本条轨迹 J 的实际纠正和翻错比例。以上均为百分制。pressure 是正确标签和对方全部候选组成的小集合内的平均交叉熵，单位为自然对数。它是逐例计算的实际损失，和在均值处估计的旧代理有区别。
- [分组读数](results/summary.csv)给出各模型、视觉等权和三模型等权的均值与跨类序样本标准差。[类序配对](results/by_order.csv)及[差值表](results/contrasts.csv)均为 arm 减 reference。above、tied、below 是差值大于零、持平和小于零的组数。仅对部分主差值计算重抽区间。区间为共用 20,000 组抽样索引的第 500 与 19,500 个有序均值。分差以百分点计，误差和损失下降为好。仅描述性使用，不推断正式测试表现。
- [动作表](results/actions.csv)中 degrees 为采用的单侧上限，零表示未改动。certified 是实际斜对称生成元的最小归一化下降，upper 是凸对偶给出的上界。gap 是二者差。solver_ok 表示数值求解器的退出标志，实际方向另有回代核对。relative 为相对 J 的附加改动范数除以 J 相对切换点的位移范数。orth_error 与 norm_error 为尝试过的最大正交误差和全局相对范数误差。old_proxy 是以类均值重构的完整旧对新损失差，old_pressure 是真实旧开发集竞争损失差。a_delta 为 A 准确率差，a_ce 为 A 完整交叉熵差，其余性能列也都相对 J。逐流 JSON 另含每次尝试和各项混合系数。
- [判定](results/decision.json)保留每批放宽 gate 和相对 FOGO 的视觉结果。[资源表](results/resources.csv)中 sketch_bytes 只计新增的两轴压缩统计。old_bytes 为 J 已有的类统计。二者均不含模型、切换点、训练器及临时空间。choose_seconds 含新增的全部消融，peak_mib 为单进程峰值分配，不等于实际部署时每步开销。

## 训练复现

用独立的干净副本，保留同级源码和已有参考结果。按 [v159d 的说明](../transfer_confirm_v159d/reproduce_zh.md)和 [v134 的依赖](../transfer_spectrum_v134/reproduce_zh.md)准备合法取得的数据、预训练权重和外部依赖。运行目录需要只读 data、resources、external.py，以及新的空 results 与 cache 目录。仓库不分发这些外部资源。

[入口](start.sh)使用原服务器 GPU 5、挂载和环境。其他机器须调整硬件、运行环境及资源位置。先执行 `MODE=check LANE=0 bash start.sh`。通过后将 LANE 分别设成 0 至 3，执行 `MODE=train LANE=0 bash start.sh` 形式的四路独立任务。保持断言，续跑保留 start_epoch、配置和已完成的逐流文件，沿用首次检查起的六小时上限。全部 36 条及四个退出状态齐全后再重算。

[训练](train.py)复用原基础训练和联合求解。时间限制下的整数求解可能随平台产生微小差异。动作在 A 上按协议依次验收，封存后记录各张量的版本，检查 B、旧开发集和新开发集的评价不修改候选。旧开发集只在第一任务结束和所有候选锁定后按既定流程读分。
