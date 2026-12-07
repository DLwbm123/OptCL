import csv
import gzip
import hashlib
import itertools
import json
import os
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
from data import World, digest
from methods import ARMS, ADAM, GAMMAS, evaluate, stats, update
from check import run as check

OUT=Path('results')
OUT.mkdir(exist_ok=True)
T=time.perf_counter
BASE=(.001,.001)
BUDGETS=(0.,.005,.02,.1)
STRESS={'angle30':5,'angle60':5,'noise_axes':3,'pure':7,'near':7,'compatible':5,'residual':5}
GRID=list(itertools.product(GAMMAS,repeat=2))
SOFT=('soft','metric','workspace')
COMPARE=('curvature','scalar_rel')

def dump(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
    tmp.replace(path)

def grid(name):
    if name in ADAM:
        return [(2.**k,.001) for k in range(-12,9)]
    if name in ('full','scalar_h','scalar_rel','diag_h','diag_g','crossfit','pilot','half','uncorrected'):
        return GRID
    return [BASE]

def training_stats(obs):
    g,s,n,raw=stats(obs['z'])
    return [raw.tolist()]+[np.linalg.eigvalsh(v).tolist() for v in (s,n,obs['h'],obs['k'])]

def shuffled(items,seed):
    items=list(items)
    random.Random(seed).shuffle(items)
    return items

def calibration(seeds,filename):
    begin=T()
    with gzip.open(OUT/filename,'wt') as fh:
        fields=['seed','arm','parameter1','parameter2','norm_gain','family_risk','failures']
        writer=csv.writer(fh); writer.writerow(fields)
        for seed in seeds:
            totals={}
            for c in range(8):
                obs,truth=World(seed,c,'main').generate()
                for arm in shuffled(ARMS,seed*8+c):
                    for cfg in grid(arm):
                        d,meta=update(arm,obs,.02,'old',cfg,truth if arm.startswith('oracle') or arm=='pilot_exact' else None)
                        gain,ng,risk,_=evaluate(d,truth)
                        key=(arm,*cfg)
                        r=totals.setdefault(key,[0.,0,0])
                        r[0]+=ng/8; r[1]=max(r[1],int(risk>.0200000201)); r[2]+=meta[-1]
            writer.writerows((seed,*k,*v) for k,v in totals.items())
            if seed%8==0:
                print('calibration',seed,round(T()-begin,2),flush=True)
    return (T()-begin)/len(seeds)

def select():
    from collections import defaultdict
    from scipy.stats import beta
    data=defaultdict(list)
    with gzip.open(OUT/'calibration.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            data[(r['arm'],float(r['parameter1']),float(r['parameter2']))].append(
                [float(r['norm_gain']),int(r['family_risk']),int(r['failures'])])
    def score(k):
        vals=np.asarray(data[k]); n=len(vals); events=int(vals[:,1].sum())
        upper=1 if events==n else beta.ppf(.95,events+1,n-events)
        return (upper<=.05,-(events if upper>.05 else 0),vals[:,0].mean())
    keys={a:max((k for k in data if k[0]==a),key=score) for a in ARMS}
    strong=max(SOFT,key=lambda a:score(keys[a]))
    return dict(config={a:list(k[1:]) for a,k in keys.items()},strong=strong,
                threshold=max(.01,.1*score(keys[strong])[-1]),state='old')

def part(seed,stress,lock,dev=False):
    stem=str(seed)
    dest=OUT/'shards'
    dest.mkdir(exist_ok=True)
    conditions=STRESS.items() if stress else [('main',i) for i in range(8)]
    names=['seed','case','condition','state','b','arm','raw_gain','norm_gain','old_cost',
           'norm','raw_norm','lambda','rho','residual','failure','pred_gain','pred_risk',
           'projection_ratio','mode0','mode1','mode2','mode3','mode3_gain','norm_scale',
           'update_hash','state_hash','solve_update_ms','draw_observe_ms','hvp_calls','train_examples']
    begin=T()
    with gzip.open(dest/(stem+'.csv.gz'),'wt') as f, gzip.open(dest/(stem+'.updates.gz'),'wb',compresslevel=1) as deltafile, gzip.open(dest/(stem+'.stats.gz'),'wt') as statfile:
        writer=csv.writer(f); writer.writerow(names)
        for case,c in conditions:
            start=T(); obs,truth=World(seed,c,case).generate(); draw=(T()-start)*1000
            spectra=training_stats(obs)
            print(json.dumps([case,c,spectra]),file=statfile)
            for state in (('old',) if stress else ('old','zero')):
                state_hash=digest(np.concatenate([obs[k].ravel() for k in ('ma','va','mq','vq')])) if state=='old' else digest(np.zeros(48*(64+4)*2))
                for b in ((.02,) if stress or state=='zero' else BUDGETS):
                    for arm in shuffled(ARMS,seed*64+c):
                        tick=T()
                        d,meta=update(arm,obs,b,state,lock['config'][arm],truth if arm.startswith('oracle') or arm=='pilot_exact' else None)
                        ms=(T()-tick)*1000
                        # Write immutable bytes before privileged evaluation, in CSV row order.
                        deltafile.write(np.asarray(d,dtype='<f8').tobytes())
                        dh=digest(d)
                        gain,ng,risk,modes=evaluate(d,truth)
                        g=obs['z'].mean(0)
                        pg=-np.sum(g*d)-.5*np.sum((d@obs['h'])*d)
                        pr=np.sum(d*obs['old'])+.5*np.sum((d@obs['k'])*d)
                        length=np.linalg.norm(d)
                        v=truth['axes'][:,3]
                        modegain=-np.sum((d@v)*(truth['mu']@v))-.5*np.sum((d@v)*((d@truth['h'])@v))
                        scale=.5*np.sum(np.linalg.solve(truth['h'],truth['mu'].T).T*truth['mu'])
                        writer.writerow([seed,case,c,state,b,arm,gain,ng,risk,length,*meta,pg,pr,
                                         length/meta[0] if meta[0] else 0,*modes,modegain,scale,dh,state_hash,ms,draw,
                                         0 if arm in ADAM or arm.startswith('oracle') or arm=='pilot_exact' else 4,512 if arm in ('pilot','pilot_exact') else 256])
    return T()-begin

def main():
    phase=sys.argv[1] if len(sys.argv)>1 else 'all'
    if phase=='dev':
        msg=check()
        print(msg,flush=True)
        cfg={a:(.03125,.001) if a in ADAM else BASE for a in ARMS}
        sec_cal=calibration(range(200001,200003),'development.csv.gz')
        sec_conf=part(200003,False,{'config':cfg},True)
        sec_stress=part(200004,True,{'config':cfg},True)
        dump(OUT/'pilot.json',dict(p0=msg,seconds_per_calibration=sec_cal,
             seconds_per_confirmation=sec_conf,seconds_per_stress=sec_stress,
             projected_seconds=128*sec_cal+256*sec_conf+128*sec_stress,
             gpu=torch.cuda.get_device_name(),torch=torch.__version__,peak_bytes=torch.cuda.max_memory_allocated()))
        print((OUT/'pilot.json').read_text(),flush=True)
        return
    if not (OUT/'pilot.json').exists():
        raise RuntimeError('development must finish before calibration')
    if (OUT/'lock.json').exists():
        raise RuntimeError('confirmation has a frozen lock; do not restart this entry')
    import hashlib
    src=Path(__file__).resolve().parent
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(src.iterdir()) if p.suffix in ('.py','.md','.sh') and not p.is_symlink()}
    dump(OUT/'manifest.json',dict(files=manifest,device=torch.cuda.get_device_name(),torch=torch.__version__,
         precision='float64',visible_device=os.environ.get('CUDA_VISIBLE_DEVICES'),origin='complete/inherited 24h clock',start_epoch=int(Path('first_epoch').read_text())))
    calibration(range(210000,210128),'calibration.csv.gz')
    lock=select()
    dump(OUT/'lock.json',lock)
    print('calibration locked',lock,flush=True)
    for start,count,stress in [(220000,256,False),(230000,128,True)]:
        for seed in range(start,start+count):
            part(seed,stress,lock)
            if seed%8==0: print('completed world',seed,flush=True)
    from cost import benchmark
    benchmark(OUT,lock)
    from report import finalize
    finalize(OUT, lock)
    print('finished',flush=True)

if __name__=='__main__':
    main()
