"""Validate and summarize one completed run from its result directory."""
import csv
import json
import statistics as stats
from pathlib import Path

from collections import Counter


def read(name):
    with open(name) as f:
        return list(csv.DictReader(f))


def summarize():
    rows=read('evaluation.csv')
    means=lambda group,key: stats.mean(float(r[key]) for r in group)
    out=['# Joint-target results','',
         'Misses count as 513 updates. Retention is checked at each method’s own first jointly qualifying update.','',
         '| Case | Arm | N | Partial at switch | Joint hits | All three | Strong loss at joint or cap | Mean capped steps | Step ratio | Time ratio | Numeric state ratio | Peak CUDA MiB |',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for case in ('main','coordinate','zero','short_fit','offset'):
        seeds=range(86000,86064) if case=='main' else range(87000,87008)
        for arm in ('adam','whole','raw','white','oracle'):
            group=[r for r in rows if (r['case'],r['arm'])==(case,arm)]
            assert Counter(int(r['seed']) for r in group)==Counter(seeds)
            if arm=='adam':
                ref=group
            partial=sum(float(r['Lu_switch'])<=.0025<float(r['Lw_switch']) for r in group)
            hit=sum(int(r['joint_step'])<=512 for r in group)
            passed=sum(int(r['passed']) for r in group)
            steps=means(group,'joint_step')
            state=max(int(r['state_bytes']) for r in group)/max(int(r['state_bytes']) for r in ref)
            peak=max(int(r['peak_cuda_bytes']) for r in group)/2**20
            out.append(f"| {case} | {arm} | {len(group)} | {partial} | {hit} | {passed} | {means(group,'Lu_at_joint'):.5g} | {steps:.2f} | {steps/means(ref,'joint_step'):.3f} | {means(group,'ms')/means(ref,'ms'):.3f} | {state:.3f} | {peak:.2f} |")
    out+=['','## Admissions before interference','',
          'Coverage is squared projection onto the protected span. The 0.90 coverage cutoff below is descriptive. '
          'False admissions count old-phase directions with a measured population error above .0025; '
          'off-span directions without an identifiable old response are excluded from that denominator.','',
          '| Case | Arm | Eligible strong directions covered / acquired | Mean u coverage | Mean w coverage | '
          'False / scored admissions | Median first old-phase admission |',
          '|---|---|---:|---:|---:|---:|---:|']
    for case in ('main','coordinate','zero','short_fit','offset'):
        for arm in ('adam','whole','raw','white','oracle'):
            group=[r for r in rows if (r['case'],r['arm'])==(case,arm)]
            eligible=[r for r in group if float(r['Lu_switch'])<=.0025]
            covered=sum(float(r['u_coverage'])>=.90 for r in eligible)
            first=[]
            risks=[]
            for row in group:
                old=[e for e in json.loads(row['promotions']) if e[0]<=int(row['warm'])]
                if old:
                    first.append(old[0][0])
                risks.extend(e[3] for e in old if e[3] is not None)
            median=stats.median(first) if first else '—'
            out.append(f"| {case} | {arm} | {covered}/{len(eligible)} | {means(group,'u_coverage'):.3f} | {means(group,'w_coverage'):.3f} | {sum(r>.0025 for r in risks)}/{len(risks)} | {median} |")
    if json.loads(Path('runtime.json').read_text()).get('physical_devices')==[6,7]:
        out+=['','## Timing by physical GPU on the main stream','',
              'Each time ratio uses the same seeds and physical GPU as its Adam reference. Each method runs through its own joint target or the common cap.','',
              '| Arm | GPU 6 mean ms | Ratio | GPU 7 mean ms | Ratio |','|---|---:|---:|---:|---:|']
        for arm in ('adam','whole','raw','white','oracle'):
            cells=[]
            for parity in (0,1):
                subset=[r for r in rows if r['case']=='main' and int(r['seed'])%2==parity]
                ms=means([r for r in subset if r['arm']==arm],'ms')
                baseline=means([r for r in subset if r['arm']=='adam'],'ms')
                cells.extend((f'{ms:.2f}',f'{ms/baseline:.3f}'))
            out.append('| '+' | '.join([arm]+cells)+' |')
    data=read('reuse.csv')
    ratios=[]
    for rep in range(7):
        groups=[[r for r in data if int(r['repeat'])==rep and r['mode']==mode] for mode in ('reuse','repeat')]
        assert all(len(g)==4 for g in groups)
        ratios.append(means(groups[0],'ms')/means(groups[1],'ms'))
    out+=['',f'Residual reuse time / duplicate-forward time, median of seven paired round ratios: {stats.median(ratios):.4f}.']
    Path('summary.md').write_text('\n'.join(out)+'\n')


if __name__=='__main__':
    summarize()
