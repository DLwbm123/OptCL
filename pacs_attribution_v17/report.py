"""Summarize the archived decision-set branches without using model checkpoints."""
import json
from pathlib import Path
from statistics import mean, median

base = Path(__file__).resolve().parent / 'results'
rows = [json.loads(p.read_text()) for p in sorted(base.glob('3*.json'))]
summary = json.loads((base/'summary.json').read_text())
arms = {'off':'关闭修正','on':'原目标，2%','self':'切换响应，2%',
        'strong':'原目标，完整投影','self_strong':'切换响应，完整投影'}
assert len(rows) == 6 * (4 + len(summary) - 2)

for row in rows:
    assert len(row['curve']) == 15 and len(row['diagnostics']) == 18
    group = [r for r in rows if (r['seed'], r['old']) == (row['seed'], row['old'])]
    assert all(r['switch_acc'] == row['switch_acc'] for r in group)
for r in rows:
    if r['mode'] == 'off':
        assert all(d['correction_ratio'] == 0 and d['raw_ce'] == d['protected_ce'] for d in r['diagnostics'])
assert all(x == 0 for x in json.loads((base/'equivalence.json').read_text()).values())

lines = ['# PACS 两域共同检查点归因结果', '',
    f'六个前缀，{len(rows)} 条新域续训。三个开发种子，各跑两个域顺序。分支从相同 OptCL 旧域状态出发；新域从零初始化 Adam 状态。差值单位为百分点，正值表示高于同学习率关闭修正的分支。',
    '', '| 新域学习率 | 目标与回拉 | 旧域最终差 | Photo 在先 | Sketch 在先 | 新域最终差 | 新域曲线均值差 | 开发筛选 |',
    '|---|---|---:|---:|---:|---:|---:|---|']
for arm in summary:
    a,orders=arm['means'],arm['order_old']
    cells=[f"{arm['lr']:g}",arms[arm['mode']],f"{a['old_end']:+.2f}",
           f"{orders['photo']:+.2f}",f"{orders['sketch']:+.2f}",f"{a['new_end']:+.2f}",
           f"{a['auc']:+.2f}",'通过' if arm['passed'] else '未通过']
    lines.append('| '+' | '.join(cells)+' |')
lines.extend(['', '## 各分支的绝对指标', '',
              '| 学习率 | 修正 | 旧域切换时 | 旧域最终 | 从切换点下降 | 历史峰值 AF | 新域最终 | 新域曲线均值 |',
              '|---|---|---:|---:|---:|---:|---:|---:|'])
for lr in (2.5e-5, 5e-5):
    for mode in arms:
        if not any(r['lr'] == lr and r['mode'] == mode for r in rows):
            continue
        group = [r for r in rows if r['lr'] == lr and r['mode'] == mode]
        values = [mean(r[k] for r in group) for k in ('switch_acc','old_end','switch_drop','af','new_end','auc')]
        lines.append('| '+' | '.join([f'{lr:g}',arms[mode]] + [f'{v:.2f}' for v in values])+' |')
lr_effects = {}
for mode in ('off', 'on'):
    scored = {lr: mean(r['old_end'] for r in rows if r['lr'] == lr and r['mode'] == mode) for lr in (2.5e-5, 5e-5)}
    lr_effects[mode] = scored[5e-5] - scored[2.5e-5]
lines.extend(['', f"将新域学习率从 2.5e−5 提高到 5e−5，关闭修正时旧域最终准确率变化 {lr_effects['off']:+.2f} 个百分点，开启时变化 {lr_effects['on']:+.2f} 个百分点。记忆效果在两档学习率之间的差为 {lr_effects['on']-lr_effects['off']:+.2f} 个百分点。"])
lines.extend(['','## 单步修正与旧域损失','',
    '同一轨迹在新域第 1、10、50 步及各轮末做单步反事实。下表先在轨迹内求均值，再等权平均六条轨迹。诊断集固定为每类最多四张旧域判定图；方向和显著性不能从相关时间点的数量推断。内部量为各方向超出半径的残差范数的均值。',
    '', '| 学习率 | 干预 | 修正后减候选步 CE | 修正后减等范数 Adam 步 CE | 内部残差变化 | 修正范数 / Adam 步范数 |',
    '|---|---|---:|---:|---:|---:|'])
def avg_excess(layers):
    return mean(value for layer in layers for value in layer)
for arm in summary:
    selected=[r for r in rows if r['mode']==arm['mode'] and r['lr']==arm['lr']]
    def diag_avg(fn):
        return mean(mean(fn(d) for d in r['diagnostics']) for r in selected)
    vals=[diag_avg(lambda d:d['protected_ce']-d['raw_ce']),
          diag_avg(lambda d:d['protected_ce']-d['matched_ce']),
          diag_avg(lambda d:avg_excess(d['after'])-avg_excess(d['before'])),
          diag_avg(lambda d:d['correction_ratio'])]
    lines.append('| '+' | '.join([f"{arm['lr']:g}", arms[arm['mode']]]+[f'{x:.6g}' for x in vals])+' |')
lines.extend(['','## 表征与分类头','',
              '以下为固定旧域诊断样本在新域末的准确率百分比。旧头含旧偏置；头和特征变化可相互作用。', '',
              '| 学习率 | 干预 | 旧特征旧头 | 旧特征新头 | 新特征旧头 | 新特征新头 |',
              '|---|---|---:|---:|---:|---:|'])
for lr,mode in sorted({(r['lr'],r['mode']) for r in rows}):
    selected=[r for r in rows if r['mode']==mode and r['lr']==lr]
    vals=[mean(r['curve'][-1]['head_feature_acc'][i] for r in selected) for i in range(4)]
    lines.append('| '+' | '.join([f'{lr:g}',arms[mode]]+[f'{x:.2f}' for x in vals])+' |')
conv=[c for r in rows for c in r['conv']]
writes=[json.loads(p.read_text())['writes'] for p in base.glob('prefix-*.json')]
full_steps=[max(k for k,_,_ in w) for w in writes if len(w)==16]
lines.extend(['','## 实现检查','',
              f"- 六个前缀的 {len(conv)} 个层批次中，空间精确收缩对自动微分的最大相对误差为 {max(c['exact_rel'] for c in conv):.6g}。池化近似的相对误差中位数为 {median(c['pooled_rel'] for c in conv):.3f}。这里以 FP32 分离池化误差。",
              f'- {len(full_steps)}/6 个前缀写满四层各四轴。写满步数分别为 {sorted(full_steps)}。',
              '- FP32 和 BF16 的单批等价性检查在确定性模式下运行，最大参数差见 equivalence.json。正式训练沿用 v0.16 的非确定性设置。',
              '', '这是旧判定集上的机制归因。共同前缀和冻结的记忆仅识别切换后修正的作用。三个种子不足以形成新的独立确认，正式保留集未启用。'])
archive = base.parent.parent / 'pacs_gate_v16' / 'results'
if archive.is_dir():
    differences = []
    for row in rows:
        if row['lr'] != 5e-5 or row['mode'] != 'off':
            continue
        candidates = [json.loads(p.read_text()) for p in archive.glob(f"confirm-{row['seed']}-*-optcl*.json")]
        prior = next(r for r in candidates if r['order'][0] == row['old'])
        differences.append(abs(prior['old'] - row['switch_acc']))
    lines.append(f"六个共同前缀的切换点准确率与 v0.16 对应归档轨迹的最大绝对差为 {max(differences):.3g} 个百分点。")
(base/'report.md').write_text('\n'.join(lines)+'\n')
