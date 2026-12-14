# v161　复算与复跑

[预设](protocol.md) · [公式](method_zh.md) · [结果](report_zh.md) · [表格](results/tables.md) · [运行起点](results/start.json)

在本目录运行命令，保留同级实验目录。建议 Python 3.10 以上版本。数值检查用 PyTorch、NumPy 与 SciPy。统计与表格仅依赖标准库，作图使用 Matplotlib 与 NumPy。

```bash
python3 -B check.py
python3 -B analyze.py
python3 -B tables.py
python3 -B plot.py
```

## 记录与数值

- [数值核查](check.py)测试完整词表与图像读出、平移不变性、自动微分、两个旧下限与对偶上界、构造冲突时的回退。复用旧类响应与几何检查。训练时实际使用的类序、种子、角度、冻结参数见 [lock.json](lock.json)。
- [终点汇总](results/summary.csv)和[放宽 gate](results/decision.json)复用 [v160 代码](../transfer_competition_v160/analyze.py)。每个 pair 文件对应一次主线基础拟合和共享起点的多个分支。图像的同流普通训练为 Adam，文本为 AdamW。base 为普通训练，joint_net 为 v159d，plain 为 v160e，reserve 为主分支。[复演核对](results/replication.csv)中 same 比较整体汇总，counts 只比较正确数、组内、跨组及另一任务抢走的计数。以本轮同流读出为主。FOGO 来自[已完成的同类序视觉参照](../transfer_repeat_v160e/references/results/)。
- [逐步表](results/steps.csv)中的 tried 是这一步尝试的角度数，accepted 表示是否真正接受，degrees 为累计上限之和。fallback 是有下限求解回到当步原方向，仍可能通过原验收。rest 在[行为汇总](results/behavior.csv)中表示整条轨迹未接受任何额外旋转。old_slack 和 teacher_slack 为选中方向减本地 v160e 方向的两项归一化一阶下降量。gap 是选中方向对应的数值上界减求得的目标，具体是哪种目标取决于是否回退。数值不足时查看原始 certificate.trial。原 [actions 表](results/actions.csv)的 attempts 在多步实验只表示最终是否存在动作，求解证据为首步。
- [面板](results/panel.csv)为已参与基础训练的新样本 F 汇总。各分支相对同流 v159d 的准确率变化记录在行为汇总的 a_delta、fit_delta、check 和 new，依次对应选向 A、训练子集 F、封存后面板 B、新开发集。cost_in 与 cost_out 为相对普通训练终点的组内和对外平均负对数几率变化，增加表示当前分差受损。旧开发集和新开发集都在选向封存后读取。
- [主比较](results/effects.csv)使用 arm 减 reference，准确率差和遗忘差以百分点报告。above、tied、below 按数值计算，both_above 要求旧分和新分同时提高。20,000 次百分位重抽以类序和种子为一个单位，视觉两个模型共同重抽，所有计算都在舍入前完成。为保留沿革，[原对照统计](results/contrasts.csv)和 [by_order](results/by_order.csv)也照常生成。[保留与追回比例](results/recovery.csv)用均值差之比，具体定义见完整表。不要对比例做截断，也不要把同一组下不同分支视为独立实验。

## 训练复现

训练依赖、环境与本地数据准备沿用 [v160e](../transfer_repeat_v160e/reproduce_zh.md) 与 [v160](../transfer_competition_v160/reproduce_zh.md)。用干净运行目录、空结果目录和缓存，连接既有只读 data、resources 与 external.py，保持同级代码和上级环境。先记录项目的实际占用，再用 `MODE=check LANE=0 bash start.sh` 检查。通过后令 LANE 分别为 0 至 3，以 `MODE=train LANE=0 bash start.sh` 的形式启动四路。四路共享首次检查的 start_epoch，六小时硬限含重试，保持已完成的整条记录。36 条全部完成后才生成统计与图表。未训练新的外部优化器。
