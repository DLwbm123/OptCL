"""Rebuild the paired report from the public per-epoch records (standard library)."""
import json
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'results'
ORDERS = {'photo': 'Photo→Sketch', 'sketch': 'Sketch→Photo'}
ARMS = ('adam', 'margin')
METRICS = ('old_end', 'new_end', 'auc')
seeds = range(316100, 316103)


def read(path):
    return json.loads(path.read_text())


def rate(n, total):
    return f'{n}/{total}（{100*n/total:.1f}%）' if total else '0/0'


def interval(values):
    # df=2, two-sided 95% Student t interval across the three seed averages.
    center = mean(values)
    hw = 4.30265273 * stdev(values) / len(values)**.5
    return f'[{center-hw:+.2f}, {center+hw:+.2f}]'


def probe_counts(pairs, arm, final):
    observations = safe = false_budget = false_class = wrong = below = 0
    for pair in pairs:
        row, write = pair[arm], pair['write']
        for epoch in row['curve'][-1:] if final else row['curve']:
            p = epoch['probe']
            for hat, real, correct, floor in zip(p['predicted'], p['real'], p['correct'], write['floor'], strict=True):
                observations += 1
                wrong += not correct
                below += real < floor - 1e-5
                if hat >= floor - 1e-5:
                    safe += 1
                    false_budget += real < floor - 1e-5
                    false_class += not correct
    return observations, safe, false_budget, false_class, wrong, below


def main():
    pairs = []
    for seed in seeds:
        for old in ORDERS:
            p = {key: read(RAW / f'{seed}-{old}-{key}.json') for key in (*ARMS, 'write')}
            p.update(seed=seed, old=old)
            w = p['write']
            assert len(set(w['ids'])) == 28 and w['shape'][0] == 28
            assert w['dense_bytes'] == 4 * 28 * w['shape'][1] and min(w['floor']) > 0
            for arm in ARMS:
                row = p[arm]
                assert (row['seed'], row['old'], row['arm'], row['lr']) == (seed, old, arm, 2.5e-5)
                assert len(row['curve']) == 15
                assert all(0 <= row[k] <= 100 for k in METRICS)
                assert all(len(e['probe']['correct']) == 28 for e in row['curve'])
            assert p['adam']['switch_acc'] == p['margin']['switch_acc']
            assert [e['steps'] for e in p['adam']['curve']] == [e['steps'] for e in p['margin']['curve']]
            p['diff'] = {k: p['margin'][k]-p['adam'][k] for k in METRICS}
            historical = ROOT.parent / 'pacs_attribution_v17/results' / f'{seed}-{old}-2.5e-05-off.json'
            historical_row = read(historical)
            p['historical_diff'] = {k: p['adam'][k]-historical_row[k] for k in METRICS}
            pairs.append(p)
    diff = {k: mean(p['diff'][k] for p in pairs) for k in METRICS}
    order_diff = {d: mean(p['diff']['old_end'] for p in pairs if p['old'] == d) for d in ORDERS}
    passed = diff['old_end'] >= 2 and min(order_diff.values()) > 0 and min(diff['new_end'], diff['auc']) >= -1
    name = '通过' if passed else '未通过'
    out = ['# PACS 全网分类余量梯度实验', '',
           f'**{name}预设开发门槛。** 六个相同旧域检查点配对，相对 2.5e-5 Adam，'
           f'旧域最终准确率平均 {diff["old_end"]:+.2f} 个百分点，新域最终 {diff["new_end"]:+.2f}，'
           f'新域 15 轮平均 {diff["auc"]:+.2f}。两个顺序的旧域差分别为 '
           f'{order_diff["photo"]:+.2f}（Photo→Sketch）与 {order_diff["sketch"]:+.2f}（Sketch→Photo）。',
           '', '## 独立 decision 集表现', '',
           '每行是一对从同一旧域检查点开始的 15 轮续训。准确率用 %，差值用百分点，等权汇总六对。', '',
           '| 种子 | 顺序 | 旧域切换时 | Adam 旧域末 | 余量法旧域末 | Δ旧域末 | Adam 新域末 | 余量法新域末 | Δ新域末 | Δ新域轮均 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for p in pairs:
        a, m, d = p['adam'], p['margin'], p['diff']
        out.append(f'| {p["seed"]} | {ORDERS[p["old"]]} | {a["switch_acc"]:.2f} | {a["old_end"]:.2f} | {m["old_end"]:.2f} | {d["old_end"]:+.2f} | {a["new_end"]:.2f} | {m["new_end"]:.2f} | {d["new_end"]:+.2f} | {d["auc"]:+.2f} |')
    out += ['', '| 六对均值 | Adam | 余量法 | 配对差 | 三种子描述性 95% 区间 |',
            '|---|---:|---:|---:|---:|']
    for k, label in zip(METRICS, ['旧域最终', '新域最终', '新域轮均']):
        grouped = [mean(p['diff'][k] for p in pairs if p['seed'] == s) for s in seeds]
        out.append(f'| {label} | {mean(p["adam"][k] for p in pairs):.2f} | {mean(p["margin"][k] for p in pairs):.2f} | {diff[k]:+.2f} | {interval(grouped)} |')
    drops = [mean(p[arm]['switch_acc'] - p[arm]['old_end'] for p in pairs) for arm in ARMS]
    out += ['', f'从切换到最后一轮，旧域准确率在 Adam 下平均下降 {drops[0]:.2f} pp，在余量法下下降 {drops[1]:.2f} pp。'
            '描述性区间用每个种子的双顺序均值，独立种子数为 3。',
            '', '## 稠密投影与真实余量', '',
            '| 顺序（合计三个种子） | 触发步 / 总步 | 最大候选超限 | 修正后最大超限 |',
            '|---|---:|---:|---:|']
    for old in ORDERS:
        epochs = [e for p in pairs if p['old'] == old for e in p['margin']['curve']]
        max_post = max(e['max_post'] for e in epochs)
        assert max_post <= .001
        out.append(f'| {ORDERS[old]} | {rate(sum(e["triggered"] for e in epochs),sum(e["steps"] for e in epochs))} | {max(e["max_pre"] for e in epochs):.5f} | {max_post:.2e} |')
    out += ['', '下表只检查写入的旧训练样本。预测安全指固定一阶余量达到其初始值的一半；数值容差 1e-5。'
            '两个“安全中”指标以该栏预测安全样本数为分母。所有轮末会重复统计同一样本。真实错分以 argmax 判定。', '',
            '| 观测 | 方法 | 预测安全 / 全部 | 安全中真实低于预算 | 安全中真实错分 | 全部真实错分 | 全部真实低于预算 |',
            '|---|---|---:|---:|---:|---:|---:|']
    for final, label in [(True, '末轮'), (False, '全部轮末')]:
        for arm in ARMS:
            n,s,b,c,w,lo = probe_counts(pairs, arm, final)
            out.append(f'| {label} | {arm} | {rate(s,n)} | {rate(b,s)} | {rate(c,s)} | {rate(w,n)} | {rate(lo,n)} |')
    start_margins = [v for p in pairs for v in p['write']['initial']]
    probe_total = 28 * len(pairs)
    a_wrong = probe_counts(pairs, 'adam', True)[4]
    m_wrong = probe_counts(pairs, 'margin', True)[4]
    out += ['', f'写入的 {probe_total} 个样本-检查点组合，初始余量最小 {min(start_margins):.2f}，'
            f'中位数 {median(start_margins):.2f}，最大 {max(start_margins):.2f}。'
            f'在这组写入点，Adam 和余量法末轮分别正确 {probe_total-a_wrong}/{probe_total}、'
            f'{probe_total-m_wrong}/{probe_total}。']
    _, safe, below, wrong, _, _ = probe_counts(pairs, 'margin', True)
    if safe == probe_total and wrong and not passed:
        out += ['', f'最后一轮投影法对全部写入点都预测余量达标，但实际有 {below} 个低于预算、'
                f'{wrong} 个已经错分。即使保留全网梯度，在这段 15 轮续训中，'
                '单次写入的一阶余量也会偏离模型的真实输出。写入点上少量改善未转化为稳定的旧域保持收益。']
    w = pairs[0]['write']
    historical = [max(abs(p['historical_diff'][k]) for p in pairs) for k in METRICS]
    out += ['', f'每条梯度有 {w["shape"][1]:,} 个参数，28 条 FP32 梯度共 {w["dense_bytes"]:,} 字节'
            f'（{w["dense_bytes"]/2**30:.2f} GiB，未计模型、Adam 和临时显存）。'
            f'每检查点写入平均 {mean(p["write"]["seconds"] for p in pairs):.1f} 秒。'
            f'含相同轮末评估的续训墙钟合计为 Adam {sum(p["adam"]["seconds"] for p in pairs):.0f} 秒，'
            f'余量法 {sum(p["margin"]["seconds"] for p in pairs):.0f} 秒。时间仅描述本次 GPU 5 运行。', '',
            f'当次 Adam 与历史同学习率关闭投影分支之间，逐对最大绝对差为旧域末 {historical[0]:.2f} pp、'
            f'新域末 {historical[1]:.2f} pp、新域轮均 {historical[2]:.2f} pp。主比较统一使用当次 Adam。',
            '', '## 证据范围', '',
            '每类从旧 train 中取四个正余量样本，使用旧标签在切换点写入梯度，后续仅用新域数据更新。'
            '新域训练中的约束针对写入点的一阶预测；旧域泛化由独立 decision 集的准确率衡量。'
            '本次只覆盖两个域、三个开发种子，正式 test 集未使用。', '',
            '运行配置与门槛见 [protocol.md](protocol.md)，逐轮配对数据、真实分类、预测和实际余量见 [results](results/)。']
    (ROOT / 'report_zh.md').write_text('\n'.join(out)+'\n')


if __name__ == '__main__':
    main()
