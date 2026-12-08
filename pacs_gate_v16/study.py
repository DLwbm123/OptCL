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

def execute(stage,seed,idx,arm,mult,cl='none'):
    key=f'{stage}-{seed}-{idx}-{arm}-{mult}-{cl}'
    dest=OUT/(key+'.json')
    cfg=dict(stage=stage,seed=seed,order=(FOUR if stage=='table' else ORDERS)[idx],arm=arm,mult=mult,cl=cl,id=key)
    if not dest.exists():
        save(Path('current.json'),cfg)
        start=time.time()
        run=subprocess.run([sys.executable,'-u','job.py'])
        if run.returncode!=0:
            save(OUT/(key+'.failure.json'),dict(config=cfg,code=run.returncode))
            raise RuntimeError(f'trajectory failed: {key}')
        print('finished',key,round(time.time()-start,1),flush=True)
    return json.loads(dest.read_text())

def mix(seq,seed):
    seq=list(seq);random.Random(seed).shuffle(seq);return seq

def low(x):
    return float(x.mean()-t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))

def gate(rows,timing=None):
    lookup={(r['seed'],r['order'][0],r['arm']):r for r in rows}
    def values(arm,metric):
        return np.array([[lookup[(s,order[0],arm)][metric] for order in ORDERS] for s in SEEDS])
    def diff(metric):
        return values('optcl',metric)-values('fogo',metric)
    af=-diff('af'); ap=diff('ap')
    actual=timing if timing else rows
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
                state=sr<=1.10,time=tr<=1.30,uncontended=all(r['concurrent_samples']==0 for r in opt+adam))
    checks={k:bool(v) for k,v in checks.items()}
    return dict(metrics=metrics,checks=checks,passed=all(checks.values()))

def run_gate():
    # Arms are paired by initial weights, stream/order, shuffle and flip generator.
    for n,a in enumerate(['optcl','fogo','muon','adam']):
        execute('smoke',316000,0,a,1.)
    cal=[execute('cal',316010,i,a,m) for i,a,m in mix(itertools.product(range(2),ARMS,RATES),316010)]
    rates={}
    for arm in ARMS:
        def score(m):
            subset=[r for r in cal if r['arm']==arm and r['mult']==m]
            return np.mean([r['ap'] for r in subset]),-np.mean([r['af'] for r in subset])
        rates[arm]=max(RATES,key=score)
    locked=OUT/'lock.json'
    if locked.exists(): assert json.loads(locked.read_text())==rates
    else: save(locked,rates)
    rows=[execute('confirm',s,i,a,rates[a]) for s in SEEDS for i,a in mix(itertools.product(range(2),ARMS),s)]
    result=gate(rows)
    if not result['checks']['uncontended'] and all(v for k,v in result['checks'].items() if k not in ('time','uncontended')):
        save(OUT/'timing_pending.json',result)
        timed=[]
        for s in SEEDS:
            for i,a in mix(itertools.product(range(2),['optcl','adam']),s):
                while subprocess.check_output(['nvidia-smi','-i','6','--query-compute-apps=pid','--format=csv,noheader']).strip():
                    time.sleep(30)
                timed.append(execute('timing',s,i,a,rates[a]))
        result=gate(rows,timed)
    save(OUT/'gate.json',result)
    print('gate',result,flush=True)

def table():
    assert json.loads((OUT/'gate.json').read_text())['passed']
    rates=json.loads((OUT/'lock.json').read_text())
    rows=[]
    for s in range(316200,316205):
        for cl,i,a in mix(itertools.product(['ewc','derpp'],range(3),ARMS),s):
            rows.append(execute('table',s,i,a,rates[a],cl))
    output=[]
    for cl,a in itertools.product(['ewc','derpp'],ARMS):
        group=[r for r in rows if r['cl']==cl and r['arm']==a]
        output.append(dict(cl=cl,arm=a,streams=len(group),**{k:np.mean([r[k] for r in group]) for k in
                      ['ap','af','train_s','state_bytes','cl_bytes','peak_bytes']}))
    save(OUT/'main_table.json',output)

if __name__=='__main__':
    table() if sys.argv[1:] else run_gate()
