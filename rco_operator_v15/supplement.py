"""Fresh-seed correction of the compatible mixed-gradient stress only."""
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
import job
from data import World,digest
from methods import evaluate
from report import interval,risk_bound

def main():
    original=job.OUT
    lock=json.loads((original/'lock.json').read_text())
    job.OUT=original/'compatible_repair'
    job.OUT.mkdir(exist_ok=True)
    job.STRESS={'compatible_mixed':5}
    World(200021,5,'compatible_mixed').generate()
    rows=[]; maximum=0.; fractions=[]
    for seed in range(231000,231128):
        job.part(seed,True,lock)
        path=job.OUT/'shards'/str(seed)
        d=pd.read_csv(str(path)+'.csv.gz'); rows.append(d)
        _,t=World(seed,5,'compatible_mixed').generate()
        eigen,v=np.linalg.eigh(t['k'])
        fractions.append(np.linalg.norm(t['mu']@v[:,eigen>1e-10])/np.linalg.norm(t['mu']))
        with gzip.open(str(path)+'.updates.gz','rb') as fh:
            for row in d.itertuples():
                arr=np.frombuffer(fh.read(192*8),dtype='<f8').reshape(48,4)
                assert digest(arr)==row.update_hash
                raw,ng,old,_=evaluate(arr,t)
                maximum=max(maximum,abs(raw-row.raw_gain),abs(ng-row.norm_gain),abs(old-row.old_cost))
            assert not fh.read(1)
    d=pd.concat(rows); assert len(d)==128*21 and maximum<1e-10
    d.to_csv(original/'compatible_repair.csv.gz',index=False)
    tab=d.pivot(index='seed',columns='arm',values='norm_gain')
    full=d[d.arm=='full']
    output=dict(seed_count=128,comparisons={a:list(interval(tab.full-tab[a])) for a in
                [lock['strong'],'curvature','scalar_rel','diag_g','diag_h']},
                max_replay_error=maximum,mean_sensitive_gradient_fraction=np.mean(fractions),
                exact_optimum_norm=.8,full_risk=risk_bound(full.old_cost>.0200000201),
                solver_failures=int(d.failure.sum()))
    (original/'compatible_repair.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output))

if __name__=='__main__':
    main()
