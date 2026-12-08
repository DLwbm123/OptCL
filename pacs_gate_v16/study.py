from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np
from scipy.stats import t

OUT=Path('results')
ARMS=['adam','muon','fogo','optcl']
ORDERS=[['photo','sketch'],['sketch','photo']]
FOUR=[['photo','art_painting','cartoon','sketch'],['art_painting','cartoon','sketch','photo'],['sketch','photo','cartoon','art_painting']]
SEEDS=list(range(316100,316106))
RATES=[1.,.5,2.]
def save(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,allow_nan=False,indent=2)+'\n')
    tmp.replace(path)

def execute(stage,seed,idx,arm,mult,cl,device,uuid):
    key=f'{stage}-{seed}-{idx}-{arm}-{mult}-{cl}'
    dest=OUT/(key+'.json')
    cfg=dict(stage=stage,seed=seed,order=(FOUR if stage=='table' else ORDERS)[idx],arm=arm,mult=mult,cl=cl,id=key)
    if not dest.exists():
        cfg['physical_gpu']=device
        config_path=Path(f'current.{device}.json')
        save(config_path,cfg)
        start=time.time()
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, RUN_CONFIG=str(config_path), RUN_DEVICE=str(device))
        run=subprocess.run(['python','-u','job.py'],env=env)
        if run.returncode!=0:
            save(OUT/(key+'.failure.json'),dict(config=cfg,code=run.returncode))
            raise RuntimeError(f'trajectory failed: {key}')
        print('finished',key,round(time.time()-start,1),flush=True)
    return json.loads(dest.read_text())

def cohort(jobs):
    devices=[int(v) for v in os.environ['RUN_DEVICES'].split(',')]
    assert len(devices)==len(set(devices)) and devices
    lanes=[[] for _ in devices]
    for job in jobs:
        stage,seed,order,arm,_,_=job
        # Pair all methods for a seed and order on one physical device.
        lane=ARMS.index(arm) if stage=='smoke' else seed+order
        lanes[lane%len(devices)].append(job)
    def run_lane(pair):
        device,lane=pair
        uuid=subprocess.check_output(['nvidia-smi','-i',str(device),'--query-gpu=uuid',
                                      '--format=csv,noheader'],text=True).strip()
        return [execute(*job,device,uuid) for job in lane]
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        return [row for lane in pool.map(run_lane,zip(devices,lanes)) for row in lane]

def mix(seq,seed):
    seq=list(seq);random.Random(seed).shuffle(seq);return seq

def low(x):
    return float(x.mean()-t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))

def gate(rows):
    lookup={(r['seed'],r['order'][0],r['arm']):r for r in rows}
    def values(arm,metric):
        return np.array([[lookup[(s,order[0],arm)][metric] for order in ORDERS] for s in SEEDS])
    def diff(metric):
        return values('optcl',metric)-values('fogo',metric)
    af=-diff('af'); ap=diff('ap')
    actual=rows
    opt=sorted([r for r in actual if r['arm']=='optcl'],key=lambda r:(r['seed'],r['order']))
    adam=sorted([r for r in actual if r['arm']=='adam'],key=lambda r:(r['seed'],r['order']))
    tr=float(np.mean([a['train_s']/b['train_s'] for a,b in zip(opt,adam)]))
    sr=max(a['state_bytes']/b['state_bytes'] for a,b in zip(opt,adam))
    metrics=dict(af_gain=af.mean(),af_lower=low(af.mean(1)),ap_delta=ap.mean(),ap_lower=low(ap.mean(1)),
                 old=diff('old').mean(),new=diff('new').mean(),auc=diff('auc').mean(),
                 order_af=af.mean(0).tolist(),order_ap=ap.mean(0).tolist(),
                 muon_ap=(values('optcl','ap')-values('muon','ap')).mean(),time_ratio=tr,state_ratio=sr)
    checks=dict(af=metrics['af_gain']>=1 and metrics['af_lower']>0,ap=metrics['ap_lower']>=-.5,
                old=metrics['old']>=-1,new=metrics['new']>=-1,auc=metrics['auc']>=-1,
                order=af.mean(0).min()>0 and ap.mean(0).min()>=-1,muon=metrics['muon_ap']>=-.5,
                valid=all(np.isfinite(r['ap']) and np.isfinite(r['af']) for r in rows))
    checks={k:bool(v) for k,v in checks.items()}
    costs=dict(time_within_previous_target=tr<=1.30,state_within_previous_target=sr<=1.10,
               uncontended=all(r['concurrent_samples']==0 for r in opt+adam))
    return dict(metrics=metrics,checks=checks,costs_descriptive=costs,passed=all(checks.values()))

def run_gate():
    # Arms are paired by initial weights, stream/order, shuffle and flip generator.
    cohort([('smoke',316000,0,a,1.,'none') for a in ARMS])
    cal=cohort([('cal',316010,i,a,m,'none') for i,a,m in mix(itertools.product(range(2),ARMS,RATES),316010)])
    rates={}
    for arm in ARMS:
        def score(m):
            subset=[r for r in cal if r['arm']==arm and r['mult']==m]
            return np.mean([r['ap'] for r in subset]),-np.mean([r['af'] for r in subset])
        rates[arm]=max(RATES,key=score)
    locked=OUT/'lock.json'
    if locked.exists(): assert json.loads(locked.read_text())==rates
    else: save(locked,rates)
    rows=cohort([('confirm',s,i,a,rates[a],'none') for s in SEEDS for i,a in mix(itertools.product(range(2),ARMS),s)])
    result=gate(rows)
    save(OUT/'gate.json',result)
    print('gate',result,flush=True)

def table():
    assert json.loads((OUT/'gate.json').read_text())['passed']
    rates=json.loads((OUT/'lock.json').read_text())
    rows=cohort([('table',s,i,a,rates[a],cl) for s in range(316200,316205)
                 for cl,i,a in mix(itertools.product(['ewc','derpp'],range(3),ARMS),s)])
    output=[]
    for cl,a in itertools.product(['ewc','derpp'],ARMS):
        group=[r for r in rows if r['cl']==cl and r['arm']==a]
        output.append(dict(cl=cl,arm=a,streams=len(group),**{k:np.mean([r[k] for r in group]) for k in
                      ['ap','af','train_s','state_bytes','cl_bytes','peak_bytes']}))
    save(OUT/'main_table.json',output)

if __name__=='__main__':
    table() if sys.argv[1:] else run_gate()
