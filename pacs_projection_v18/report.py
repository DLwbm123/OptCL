"""Rebuild the six-pair development report from published JSON."""
from pathlib import Path
import json
from statistics import mean

base = Path(__file__).resolve().parent / 'results'
prior = base.parent.parent / 'pacs_attribution_v17' / 'results'
gate = json.loads((base/'gate.json').read_text())
text = ['# PACS 低学习率完整投影', '',
        '六个共同旧域检查点，新域学习率 2.5e-5。所有差值均为完整投影减去同学习率关闭修正，以百分点为单位。原始配对差决定开发门槛，三个种子用于描述性区间。', '',
        '| 种子 | 旧域 | 旧域最终差 | 新域最终差 | 新域逐轮均值差 |',
        '|---:|---|---:|---:|---:|']
arms = {'关闭':[], '完整投影':[]}
states = {k:[] for k in ('checkpoint','adam','projected')}
max_gram = max_post = max_pre = 0
for pair in gate['pairs']:
    seed, old = pair['seed'], pair['old']
    stem = f'{seed}-{old}'
    on = json.loads((base/f'{stem}-2.5e-05-strong.json').read_text())
    off = json.loads((prior/f'{stem}-2.5e-05-off.json').read_text())
    assert on['switch_acc'] == off['switch_acc']
    assert all(abs(on[k] - off[k] - pair[k]) < 1e-10 for k in gate['means'])
    arms['关闭'].append(off)
    arms['完整投影'].append(on)
    text.append(f"| {seed} | {old} | {pair['old_end']:+.2f} | {pair['new_end']:+.2f} | {pair['auc']:+.2f} |")
    audit = json.loads((base/f'audit-{stem}.json').read_text())
    max_gram = max(max_gram,*audit['orthogonality'])
    max_post = max(max_post,max(max(step) for step in audit['post_max_per_bank_by_step']))
    for key in states:
        states[key].append(audit['first'][key])
    max_pre = max(max_pre, max(max(layer) for layer in audit['first']['adam']['excess']))
text += ['', '| 六组均值 | 旧域最终准确率 | 新域最终准确率 | 新域逐轮均值 |',
         '|---|---:|---:|---:|']
for arm, rows in arms.items():
    text.append('| '+' | '.join([arm]+[f"{mean(r[k] for r in rows):.2f}%" for k in gate['means']])+' |')
text += ['', '| 指标 | 平均配对差 | 按种子计算的 95% t 区间 |', '|---|---:|---:|']
for name,k in [('旧域最终','old_end'),('新域最终','new_end'),('新域逐轮均值','auc')]:
    lo, hi = gate['seed_ci95'][k]
    text.append(f"| {name} | {gate['means'][k]:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
text += ['', f"Photo 在先与 Sketch 在先的旧域平均增量分别为 {gate['order_old']['photo']:+.2f}、{gate['order_old']['sketch']:+.2f}。开发判定：{'通过' if gate['passed'] else '未通过'}。",
         '', '## 首步测量', '', '固定旧域诊断样本（每类四张），报告六条轨迹均值。超限量先在各轨迹的所有层和槽位取最大值。', '',
         '| 状态 | 交叉熵 | 准确率 | 最大超限量的均值 |', '|---|---:|---:|---:|']
for key, label in [('checkpoint','旧域检查点'),('adam','新域第一次 Adam 更新后'),('projected','第一次完整投影后')]:
    group = states[key]
    exc = mean(max(max(layer) for layer in r['excess']) for r in group)
    text.append(f"| {label} | {mean(r['ce'] for r in group):.6f} | {mean(r['acc'] for r in group):.2f}% | {exc:.6g} |")
text += ['', f'所有银行中最大的正交误差（Frobenius 范数）为 {max_gram:.6g}。首次 Adam 步后跨六组最大超限量为 {max_pre:.6g}。全程逐次完整投影后最大剩余超限量为 {max_post:.6g}。原方向、目标与半径直接从旧域前缀读取。',
         '', '本组实验仅在旧域切换后启用完整投影，使用 v0.17 已用于开发的判定集；正式测试集未启用。']
(base/'report.md').write_text('\n'.join(text)+'\n')
