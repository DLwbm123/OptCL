"""Merge both completed device shards and validate all paired results."""
import csv
import gzip
import json
import math
import shutil
import statistics as stats
from collections import Counter
from pathlib import Path


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def merge(out):
    if Path('exit.txt').read_text().strip()!='0':
        raise SystemExit('Both GPU workers must exit normally')
    out.mkdir()
    shards=[Path(f'part{i}/results') for i in (0,1)]
    (out/'runtime.json').write_text(json.dumps([json.loads((p/'runtime.json').read_text()) for p in shards],indent=2)+'\n')
    for name in ('curves.csv.gz','windows.csv','evaluation.csv'):
        opener=gzip.open if name.endswith('.gz') else open
        kwargs={'compresslevel':2} if opener is gzip.open else {}
        with opener(out/name,'xt',newline='',**kwargs) as dst:
            header=None
            for shard in shards:
                with opener(shard/name,'rt',newline='') as src:
                    line=src.readline()
                    if header is None:
                        header=line
                        dst.write(line)
                    assert line==header
                    shutil.copyfileobj(src,dst)


def summarize(out):
    rows=read(out/'evaluation.csv')
    windows=read(out/'windows.csv')
    runs={arm:sorted((r for r in rows if r['arm']==arm),key=lambda r:int(r['seed']))
          for arm in ('adam','marginal','joint')}
    for group in runs.values():
        assert [int(r['seed']) for r in group]==list(range(90000,90064))
    assert len(rows)==192
    counts=Counter()
    with gzip.open(out/'curves.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            key=(r['arm'],int(r['seed']))
            assert counts[key]==int(r['step'])
            counts[key]+=1
    assert len(counts)==192 and set(counts.values())=={1121}
    def mean(group,key):
        return stats.mean(float(r[key]) for r in group)
    ref=runs['adam']
    lines=['# Online paired verifier comparison','',
           '64 fresh seeds per arm. Joint requires both the new task and weak direction to reach target on the same iterate; all three additionally requires retaining the strong direction on that iterate. Misses count as 1025 steps.','',
           '| Arm | Joint hits | All three | Mean capped steps | Steps / Adam | Train ms | Time / Adam | Numeric bytes / Adam | Peak CUDA MiB |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm,g in runs.items():
        hit=sum(int(r['joint_step'])<=1024 for r in g)
        passed=sum(int(r['passed']) for r in g)
        steps,ms=mean(g,'joint_step'),mean(g,'ms')
        state=max(int(r['state_bytes']) for r in g)/max(int(r['state_bytes']) for r in ref)
        peak=max(int(r['peak_cuda_bytes']) for r in g)/2**20
        lines.append(f'| {arm} | {hit}/64 | {passed}/64 | {steps:.2f} | {steps/mean(ref,"joint_step"):.3f} | {ms:.2f} | {ms/mean(ref,"ms"):.3f} | {state:.3f} | {peak:.2f} |')
    lines+=['','## Matched seed outcomes','','| Endpoint | Both | Newly passed with joint regression | Lost with joint regression | Neither | Two-sided exact McNemar p |','|---|---:|---:|---:|---:|---:|']
    for name,success in [('Joint target',lambda r:int(r['joint_step'])<=1024),('All three',lambda r:bool(int(r['passed'])))]:
        pairs=Counter((success(x),success(y)) for x,y in zip(runs['marginal'],runs['joint']))
        win,loss=pairs[False,True],pairs[True,False]
        n=win+loss
        p=min(1,2*sum(math.comb(n,i) for i in range(min(win,loss)+1))/2**n)
        lines.append(f'| {name} | {pairs[True,True]} | {win} | {loss} | {pairs[False,False]} | {p:.4g} |')
    lines+=['','## Old-phase window audit','','Counts aggregate windows or admissions and are descriptive. Each arm follows its own trajectory after the first differing update. Oracle risks are logged only in separate deterministic replay.','',
            '| Arm | Scored windows | Energy OK and true window risk low | Of these rejected | Admitted | Average true risk high among admitted | Last pre-update risk high among admitted | Post-write risk high among admitted | Window mean low, post high | Last pre low, post high | Seeds with old-phase admission | Strong coverage at switch among seeds that acquired it |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ('marginal','joint'):
        g=[r for r in windows if r['arm']==arm]
        good=[r for r in g if int(r['energy_ok']) and float(r['mean_risk'])<=.0025]
        admitted=[r for r in g if int(r['stored'])]
        post=[r for r in admitted if float(r['post_risk'])>.0025]
        acquired=[r for r in runs[arm] if float(r['Lu_switch'])<=.0025]
        covered=sum(float(r['u_coverage'])>=.90 for r in acquired)
        lines.append(f'| {arm} | {len(g)} | {len(good)} | {sum(not int(r["stored"]) for r in good)} | {len(admitted)} | {sum(float(r["mean_risk"])>.0025 for r in admitted)} | {sum(float(r["last_pre_risk"])>.0025 for r in admitted)} | {len(post)} | {sum(float(r["mean_risk"])<=.0025 for r in post)} | {sum(float(r["last_pre_risk"])<=.0025 for r in post)} | {len(set(r["seed"] for r in admitted))} | {covered}/{len(acquired)} |')
    lines+=['','## First differing old-phase decision on an identical trajectory','',
            'Each seed contributes at most one window. Both arms had the same candidate and weights up to this decision. '
            'A post-update error above .0025 at this first divergence describes the response that would actually be saved.','',
            '| First difference | Seeds | True mean risk low | Post-update risk low |','|---|---:|---:|---:|']
    by_key={(r['arm'],int(r['seed']),int(r['step'])):r for r in windows}
    first={'joint admits / marginal rejects':[], 'marginal admits / joint rejects':[]}
    for seed in range(90000,90064):
        for t in range(12,97,12):
            left=by_key.get(('marginal',seed,t))
            right=by_key.get(('joint',seed,t))
            if left is None and right is None:
                continue
            assert left is not None and right is not None
            for k in ('strong_overlap','mean_risk','last_pre_risk','post_risk'):
                assert math.isclose(float(left[k]),float(right[k]),abs_tol=1e-9)
            if left['stored']!=right['stored']:
                label='joint admits / marginal rejects' if int(right['stored']) else 'marginal admits / joint rejects'
                first[label].append(right)
                break
    for label,g in first.items():
        lines.append(f'| {label} | {len(g)} | {sum(float(r["mean_risk"])<=.0025 for r in g)} | {sum(float(r["post_risk"])<=.0025 for r in g)} |')
    lines+=['','## Paired hardware splits','','| GPU | Arm | All three | Time / same-card Adam |','|---|---|---:|---:|']
    for parity in (0,1):
        for arm,g in runs.items():
            sub=g[parity::2]
            lines.append(f'| {6+parity} | {arm} | {sum(int(r["passed"]) for r in sub)}/32 | {mean(sub,"ms")/mean(ref[parity::2],"ms"):.3f} |')
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    output=Path('results')
    merge(output)
    summarize(output)
