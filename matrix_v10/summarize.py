"""Regenerate results/tables.md with Python and NumPy from the published CSV."""
import csv
import json
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parent/'results'
with (root/'evaluation.csv').open() as f:
    rows=list(csv.DictReader(f))
rates=json.loads((root/'selection.json').read_text())
cases=('on','off','short','weak')
arms=('adam','euclidean','metric','anchor','immediate','oracle')
out=['# Hidden-boundary matrix results','',
     'All means include all 32 evaluation seeds. Old loss at target uses the final new-phase loss on misses. Time measures training work through the actual crossing or the final allowed update. Numeric state counts are separate from peak resident memory.','']
boot=np.random.default_rng(901).integers(0,32,(10000,32))
def col(data,key):
    return np.array([float(r[key]) for r in data])
def cell(case,arm,rate):
    data=sorted((r for r in rows if r['case']==case and r['arm']==arm and float(r['rate'])==rate),key=lambda r:int(r['seed']))
    assert [int(r['seed']) for r in data]==list(range(82000,82032))
    return data

for name in ('Selected','Common .02'):
    out.extend(['## '+name+' learning rates','',
        '| Stream | Arm | LR | Acquired /32 | Reached /32 | Old at target | Δ old vs Adam [95% paired CI] | Steps | Step ratio | Train ms | Time ratio | Numeric bytes | Promoted by switch /32 | Old span coverage | Return steps | New loss at recovery |',
        '|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for case in cases:
        ref=cell(case,'adam',rates['adam'] if name=='Selected' else .02)
        for arm in arms:
            lr=rates[arm] if name=='Selected' else .02
            data=cell(case,arm,lr)
            def avg(k): return col(data,k).mean()
            delta=col(data,'old_target')-col(ref,'old_target')
            lo,hi=np.quantile(delta[boot].mean(axis=1),[.025,.975])
            out.append(f"| {case} | {arm} | {lr:.2f} | {sum(col(data,'old_acq')<=.005)} | {sum(col(data,'hit')<=96)} | {avg('old_target'):.6g} | {delta.mean():.5g} [{lo:.5g}, {hi:.5g}] | {avg('hit'):.2f} | {avg('hit')/col(ref,'hit').mean():.2f} | {avg('ms'):.3f} | {avg('ms')/col(ref,'ms').mean():.2f} | {int(col(data,'state_bytes').max())} | {sum(col(data,'promotion_at_switch')>0)} | {avg('coverage_at_switch'):.3f} | {avg('return_step'):.2f} | {avg('return_new'):.4g} |")
    out.append('')
out+=['## Fixed budgets at selected rates','','Entries are mean actual old / new loss.','','| Stream | Arm | 2 updates | 16 updates | 32 updates | 96 updates |','|---|---|---:|---:|---:|---:|']
for case in cases:
    for arm in arms:
        data=cell(case,arm,rates[arm])
        values=['%.4g / %.4g'%(col(data,'old_'+str(t)).mean(),col(data,'new_'+str(t)).mean()) for t in (2,16,32,96)]
        out.append('| '+' | '.join([case,arm]+values)+' |')
(root/'tables.md').write_text('\n'.join(out)+'\n')

for folder,first,variants in (
    ('results',83000,('adam','anchor','shared','soft_euclidean')),
    ('fit_results',84000,('adam','soft_euclidean','fit'))):
    target=root.parent/'cost'/folder
    with (target/'evaluation.csv').open() as f:
        cohort=list(csv.DictReader(f))
    out=['# Independent evaluation at learning rate 0.02','',
         'Paired percentile intervals resample the same 32 seeds across arms. Timing is CPU training time to the target.','',
         '| Case | Arm | Acquired /32 | Hit /32 | Promoted before interference /32 | Old loss at switch | Old loss at target | Paired old difference vs Adam [95% CI] | Steps | Ratio | Training time (ms) | Time ratio | State (bytes) |',
         '|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|']
    for case in cases:
        for arm in variants:
            data=sorted((r for r in cohort if r['case']==case and r['arm']==arm),key=lambda r:int(r['seed']))
            assert [int(r['seed']) for r in data]==list(range(first,first+32))
            if arm=='adam':
                ref=data
            delta=col(data,'old_target')-col(ref,'old_target')
            lo,hi=np.quantile(delta[boot].mean(axis=1),[.025,.975])
            old=col(data,'old_acq')
            hit=col(data,'hit')
            ms=col(data,'ms').mean()
            out.append(f"| {case} | {arm} | {sum(old<=.005)} | {sum(hit<=96)} | {sum(col(data,'promotion_at_switch')>0)} | {old.mean():.5g} | {col(data,'old_target').mean():.6g} | {delta.mean():.5g} [{lo:.5g}, {hi:.5g}] | {hit.mean():.2f} | {hit.mean()/col(ref,'hit').mean():.2f} | {ms:.3f} | {ms/col(ref,'ms').mean():.2f} | {int(max(col(data,'state_bytes')))} |")
    (target/'tables.md').write_text('\n'.join(out)+'\n')
