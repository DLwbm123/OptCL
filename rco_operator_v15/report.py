"""Summarize paired worlds after the last immutable update has been recorded."""
import csv
import gzip
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta, ttest_1samp


def interval(x,level=.95):
    x=np.asarray(x,dtype=float)
    r=np.random.default_rng(57103)
    samples=x[r.integers(len(x),size=(10000,len(x)))].mean(1)
    return x.mean(),*np.quantile(samples,[(1-level)/2,(1+level)/2])

def risk_bound(r):
    n=len(r); k=int(r.sum())
    return k,n,1. if k==n else beta.ppf(.95,k+1,n-k)

def holm(ps):
    order=np.argsort(ps)
    out=np.zeros(len(ps))
    out[order]=np.minimum(1,np.maximum.accumulate((len(ps)-np.arange(len(ps)))*np.asarray(ps)[order]))
    return out

def finalize(out,lock):
    files=sorted((out/'shards').glob('2[23]*.csv.gz'))
    assert len(files)==384
    frames=[]
    with gzip.open(out/'steps.csv.gz','wb',compresslevel=5) as merged:
        for i,f in enumerate(files):
            frame=pd.read_csv(f)
            frames.append(frame)
            with gzip.open(f,'rb') as part:
                if i: part.readline()
                shutil.copyfileobj(part,merged)
    d=pd.concat(frames,ignore_index=True)
    assert not d.duplicated(['seed','case','condition','state','b','arm']).any()
    assert np.isfinite(d[['norm_gain','old_cost','norm','mode3_gain']]).all().all()
    assert len(d)==(256*8*5+128*7)*21
    # Independently replay all archived bytes in one pass before publication.
    from data import World,digest
    from methods import evaluate
    replay_max=0.
    for path,frame in zip(files,frames):
        seed=int(path.name.split('.')[0])
        with gzip.open(path.with_name(str(seed)+'.updates.gz'),'rb') as fh:
            for (case,cond),group in frame.groupby(['case','condition'],sort=False):
                _,truth=World(seed,int(cond),case).generate()
                buf=fh.read(len(group)*192*8)
                updates=np.frombuffer(buf,dtype='<f8').reshape(len(group),48,4)
                for a,row in zip(updates,group.itertuples()):
                    assert digest(a)==row.update_hash
                    raw,ng,cost,_=evaluate(a,truth)
                    replay_max=max(replay_max,abs(raw-row.raw_gain),abs(ng-row.norm_gain),abs(cost-row.old_cost))
            assert not fh.read(1)
    assert replay_max<1e-10
    d['violation']=d.old_cost>d.b+1e-10+1e-6*d.b
    d['target_gain']=d.mode3_gain/d.norm_scale
    main=d[(d.case=='main')&(d.state=='old')&(d.b==.02)]
    def wide(group,metric='norm_gain'):
        return group.groupby(['seed','arm'])[metric].mean().unstack()
    def diff(table,arm):
        return table['full']-table[arm]
    tab=wide(main)
    strong=lock['strong']
    refs=[strong,'curvature','scalar_rel']
    gaps=[diff(tab,a) for a in refs]
    ps=[ttest_1samp(x,0,alternative='greater').pvalue if x.std()>0 else float(x.mean()<=0) for x in gaps]
    stats=[[*interval(x),p] for x,p in zip(gaps,holm(ps))]
    model=main[main.arm=='full']
    events=risk_bound(model.groupby('seed').violation.max())
    metrics=[]
    for (case,state,b,arm),sub in d.groupby(['case','state','b','arm']):
        e,n,up=risk_bound(sub.groupby('seed').violation.max())
        vals=sub.groupby('seed')[['norm_gain','raw_gain','old_cost']].mean()
        metrics.append([case,state,b,arm,n,*interval(vals.norm_gain),vals.raw_gain.mean(),
                        vals.old_cost.mean(),e,up,sub.failure.sum(),sub.solve_update_ms.mean()])
    pd.DataFrame(metrics,columns=['case','state','budget','arm','n','norm_gain','lo','hi','raw_gain','old_cost','risk_families','risk_upper','fallbacks','solve_update_ms']).to_csv(out/'budget_curve.csv',index=False)
    d.groupby(['case','condition','state','b','arm'])[['mode0','mode1','mode2','mode3','mode3_gain','norm_gain','raw_gain','old_cost']].mean().to_csv(out/'allocation.csv')
    stress=[]
    for case in ('angle30','angle60','noise_axes','near','compatible','residual'):
        table=wide(d[d.case==case])
        for a in [strong,'diag_g','diag_h']:
            stress.append([case,a,*interval(diff(table,a))])
    pd.DataFrame(stress,columns=['case','reference','diff','lo','hi']).to_csv(out/'stress.csv',index=False)
    pure=wide(d[d.case=='pure'],'target_gain')
    harm=-diff(pure,'curvature')
    harmup=interval(harm,.9)[2]
    passed=all(p<.05 and lo>0 for _,lo,_,p in stats) and stats[0][0]>=lock['threshold'] and events[-1]<=.05 and harmup<=.002 and all(row[3]>=-.005 for row in stress if row[1]==strong and row[0].startswith('angle'))
    matrix=all(row[3]>0 for row in stress if row[0].startswith('angle') and row[1] in ('diag_h','diag_g'))
    # Matrix superiority is an extra predeclared requirement for the full operator.
    decision='advance' if passed and matrix else 'reconstruct'
    lines=['# P1 配对结果','',f'机制决策为 **{decision}**。主比较使用校准选出的 {strong}，实际效应门槛 {lock["threshold"]:.5f}。正数表示完整算子提高新任务归一化收益。','',
           '|对照|配对改善|95% 配对区间|Holm p|','|---|---:|---:|---:|']
    lines += [f'|{a}|{v:.5f}|[{lo:.5f}, {hi:.5f}]|{p:.4g}|' for a,(v,lo,hi,p) in zip(refs,stats)]
    lines += ['',f'主组真实风险事件 {events[0]}/{events[1]}，单侧 95% 上界 {events[2]:.3%}。纯噪声目标模态额外损害上界 {harmup:.5f}，阈值 0.002。',
              f'原计划机制门槛 {passed}，新增异基矩阵优势门槛 {matrix}。全部更新复算最大误差 {replay_max:.3g}。',
              '', '|诊断|相对强 Adam 的配对改善|95% 区间|','|---|---:|---:|']
    for a in ['oracle','pilot_exact','pilot','full','diag_h','diag_g']:
        avg,lo,hi=interval(tab[a]-tab[strong]); lines.append(f'|{a}|{avg:.5f}|[{lo:.5f}, {hi:.5f}]|')
    lines+=['','相同种子的八条件先聚合。置信区间使用按种子有放回抽样 10,000 次。小矩阵求解和回传成本含在混合 CPU/GPU 实现中。此处单步收益不能直接换算成训练加速。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    (out/'decision.json').write_text(json.dumps(dict(decision=decision,original_gate=bool(passed),matrix_gate=bool(matrix),replay_max=replay_max),indent=2))
