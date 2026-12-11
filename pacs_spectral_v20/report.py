"""Rebuild the paired comparison from the small JSON records."""
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
RAW = ROOT/'results'
ARMS = ('adam','hard','soft')
LABEL = {'adam':'Adam','hard':'硬投影','soft':'谱预算'}
ORDER = {'photo':'Photo→Sketch','sketch':'Sketch→Photo'}


def read(path):
    return json.loads(path.read_text())


def delta(p, k, arm, baseline):
    return p[arm][k] - p[baseline][k]


def report():
    pairs = []
    for seed in range(316100,316103):
        for old in ORDER:
            name = f'{seed}-{old}'
            w = read(RAW/f'{name}-write.json')
            p = dict(seed=seed,old=old,write=w)
            for arm in ARMS:
                r = read(RAW/f'{name}-{arm}.json')
                assert (r['old'],r['seed'],r['arm']) == (old,seed,arm)
                assert len(r['curve']) == 15 and all(0 <= r[k] <= 100 for k in ('auc','new_end','old_end'))
                for j in (0,4,14):
                    a = r['curve'][j]['audit']
                    assert len(a['full']) == len(a['retained']) == len(w['layers'])
                    assert 0 <= a['lost'] <= a['base_correct'] <= a['n']
                p[arm] = r
            assert len({p[arm]['switch'] for arm in ARMS}) == 1
            prev = read(ROOT.parent/'pacs_margin_v19/results'/f'{name}-adam.json')
            p['max_repro'] = max(abs(a[k]-b[k]) for a,b in zip(p['adam']['curve'],prev['curve']) for k in ('new','old'))
            pairs.append(p)
    def avg(k,arm='soft',base='adam',old=None):
        return mean(delta(p,k,arm,base) for p in pairs if old is None or p['old']==old)
    passed = (avg('old_end') >= 2 and all(avg('old_end',old=d)>0 for d in ORDER)
              and min(avg('auc'),avg('new_end')) >= -1)
    lines = ['# PACS 全层谱加权累计响应预算', '',
             f'**{"通过" if passed else "未通过"}预定开发门槛。** 谱预算相对 Adam 的六对平均差为旧域最终 '
             f'{avg("old_end"):+.2f} pp、新域最终 {avg("new_end"):+.2f} pp、新域逐轮均值 {avg("auc"):+.2f} pp。'
             f'相对硬投影，新域最终与逐轮均值分别为 {avg("new_end",base="hard"):+.2f}、{avg("auc",base="hard"):+.2f} pp。',
             '', '## 六个共同检查点', '',
             '|种子|顺序|切换时旧域|Adam 旧/新末|硬投影 旧/新末|谱预算 旧/新末|谱−Adam 旧域末差|',
             '|---|---|---:|---:|---:|---:|---:|']
    for p in pairs:
        values = [f'{p[a]["old_end"]:.2f} / {p[a]["new_end"]:.2f}' for a in ARMS]
        lines.append('| '+' | '.join([str(p['seed']),ORDER[p['old']],f'{p["adam"]["switch"]:.2f}',*values,
                                    f'{delta(p,"old_end","soft","adam"):+.2f}'])+' |')
    lines += ['', '|方法|旧域最终 %|从切换到末轮下降 pp|新域最终 %|新域轮均 %|',
              '|---|---:|---:|---:|---:|']
    for a in ARMS:
        rr = [p[a] for p in pairs]
        lines.append(f'|{LABEL[a]}|{mean(r["old_end"] for r in rr):.2f}|{mean(r["switch"]-r["old_end"] for r in rr):.2f}|'
                     f'{mean(r["new_end"] for r in rr):.2f}|{mean(r["auc"] for r in rr):.2f}|')
    lines += ['', '|顺序|谱−Adam 旧域第 1 轮|旧域第 5 轮|旧域末轮|新域末轮|新域轮均|',
              '|---|---:|---:|---:|---:|---:|']
    for old in ORDER:
        sub = [p for p in pairs if p['old']==old]
        vals = [mean(p['soft']['curve'][j]['old']-p['adam']['curve'][j]['old'] for p in sub) for j in (0,4,14)]
        vals += [avg(k,old=old) for k in ('new_end','auc')]
        lines.append('|'+ORDER[old]+'|'+ '|'.join(f'{x:+.2f}' for x in vals)+'|')
    byseed = [mean(delta(p,'old_end','soft','adam') for p in pairs if p['seed']==s) for s in range(316100,316103)]
    hw = 4.30265273*stdev(byseed)/(3**.5)
    lines += ['',f'以三个种子的双顺序均差为单位，谱预算相对 Adam 的旧域末差描述性 95% t 区间为 '
              f'[{mean(byseed)-hw:+.2f}, {mean(byseed)+hw:+.2f}] pp。'
              f'本次 Adam 与 v0.19 的两域逐轮准确率最大绝对差为 {max(p["max_repro"] for p in pairs):.2f} pp。',
              '', '## 预算是否改变了训练', '',
              '下表的最大值跨同顺序的三个检查点、所有层。低秩比值使用旧 train 统计和完整旧响应尺度。'
              '完整比值在独立旧 decision 输入上直接测量，包含所有输入方向。两个比值使用的样本不同。'
              '翻错数由独立 FP32 前向计算，包括切换时正确而末轮错误的样本，同一图像跨种子重复计数。'
              '主准确率使用原 BF16 评测。', '',
              '|顺序|方法|触发步/总步|末轮最大低秩 RMS 比|末轮最大完整 RMS 比|末轮翻错/切换时正确|',
              '|---|---|---:|---:|---:|---:|']
    for old in ORDER:
        for arm in ARMS:
            rr = [p[arm] for p in pairs if p['old']==old]
            ep = [e for r in rr for e in r['curve']]
            probes = [r['curve'][-1]['audit'] for r in rr]
            lines.append(f'|{ORDER[old]}|{LABEL[arm]}|{sum(e["active"] for e in ep)}/{sum(e["steps"] for e in ep)}|'
                         f'{max(max(a["retained"]) for a in probes):.4f}|{max(max(a["full"]) for a in probes):.4f}|'
                         f'{sum(a["lost"] for a in probes)}/{sum(a["base_correct"] for a in probes)}|')
    soft_eps = [e for p in pairs for e in p['soft']['curve']]
    hits = {}
    for p in pairs:
        for e in p['soft']['curve']:
            for name,n in zip(p['write']['layers'],e['layers']):
                hits[name] = hits.get(name,0) + n
    ranking = sorted(((n,name) for name,n in hits.items() if n),reverse=True)
    lines += ['', f'谱预算在 {sum(e["active"] for e in soft_eps)}/{sum(e["steps"] for e in soft_eps)} 步触发。'
              +'触发最多的层及次数为 '+('、'.join(f'{name} ({n})' for n,name in ranking[:5]) or '无')+'。']
    lines += ['', '|种子|旧域|谱预算首个触发轮次|触发步/总步|首轮旧域差 vs Adam|',
              '|---|---|---:|---:|---:|']
    for p in pairs:
        ep = p['soft']['curve']
        first = next((str(j) for j,e in enumerate(ep,1) if e['active']), '未触发')
        lines.append(f'|{p["seed"]}|{p["old"]}|{first}|{sum(e["active"] for e in ep)}/{sum(e["steps"] for e in ep)}|'
                     f'{ep[0]["old"]-p["adam"]["curve"][0]["old"]:+.2f}|')
    lines += ['', f'硬投影相对 Adam 的旧域最终、新域最终、新域轮均分别为 '
              f'{avg("old_end",arm="hard"):+.2f}、{avg("new_end",arm="hard"):+.2f}、'
              f'{avg("auc",arm="hard"):+.2f} pp。硬投影始终执行，步数指执行次数。']
    w = pairs[0]['write']['layers']
    nbytes = sum(v['bytes'] for v in w.values())
    fracs = [v['trace_fraction'] for p in pairs for v in p['write']['layers'].values() if not v['bn']]
    lines += ['', '## 状态与成本', '',
              f'覆盖 {len(w)} 个仿射模块（含 {sum(v["bn"] for v in w.values())} 个 BN）。'
              f'跨六个检查点，非 BN 层保留的输入谱能量占比范围为 {min(fracs):.1%}–{max(fracs):.1%}。'
              f'每个旧域的部署用记忆数值载荷为 {nbytes:,} 字节（含 CPU 特征值副本与预算尺度，'
              '不含 Python 对象、建库过程完整矩阵、旧检查点与仅供诊断的模型副本）。'
              f'一次性建库平均 {mean(p["write"]["seconds"] for p in pairs):.1f} 秒。',
              '', '|方法|六条续训的训练秒数（合计）|三次完整诊断秒数（六条合计）|','|---|---:|---:|']
    for arm in ARMS:
        epochs=[e for p in pairs for e in p[arm]['curve']]
        lines.append(f'|{LABEL[arm]}|{sum(e["train_s"] for e in epochs):.1f}|{sum(e.get("audit_s",0) for e in epochs):.1f}|')
    lines += ['', '已知域切换点，单旧域统计，三个开发种子。新域优化只使用新域训练样本；完整旧响应和翻错率仅用于观察。'
              '所有训练曲线及逐层记录见 [results](results/)，复现配置与开发验收见 [protocol.md](protocol.md)。']
    (ROOT/'report_zh.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    report()
