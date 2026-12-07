"""Execute one phase from an empty result directory."""
import csv
import gzip
import json
import os
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run as study


def run():
    if any(Path.cwd().iterdir()):
        raise SystemExit('Use a fresh directory')
    device=torch.device('cuda:0')
    torch.set_num_threads(1)
    study.H=1536
    if os.environ.get('RUN_PHASE')=='setup':
        rows=[]
        for seed in range(88000,88008):
            data=study.stream(seed,'main',96,device)
            for arm in ('adam','oracle'):
                row,_=study.trial(data,seed,'main',96,arm,horizon=1536)
                rows.append(row)
        counts={h:[sum(r['joint_step']<=h for r in rows if r['arm']==arm)
                   for arm in ('adam','oracle')] for h in (768,1024,1536)}
        cap=next((h for h, hits in counts.items() if min(hits)>=7),None)
        with open('calibration.csv','x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        with open('selection.json','x') as f:
            json.dump(dict(cap=cap,arm_order=['adam','oracle'],counts=counts),f)
        print('Frozen joint-target horizon:',cap,flush=True)
        if cap is None:
            raise SystemExit(2)
        return
    part=int(os.environ['RUN_PART'])
    assert part in (0,1)
    cap=json.loads(Path('../setup/selection.json').read_text())['cap']
    assert cap in (768,1024,1536)
    with open('evaluation.csv','x',newline='') as out,gzip.open('curves.csv.gz','xt',compresslevel=2,newline='') as curves:
        writer=None
        steps=csv.writer(curves)
        steps.writerow(('seed','arm','step','Lu','Lw','Lnew','slots'))
        for seed in range(89000+part,89064,2):
            data=study.stream(seed,'main',96,device)
            arms=list(study.ARMS)
            random.Random(seed).shuffle(arms)
            for arm in arms:
                row,curve=study.trial(data,seed,'main',96,arm,horizon=cap)
                if writer is None:
                    writer=csv.DictWriter(out,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                steps.writerows((seed,arm,*point) for point in curve)
            out.flush()
    print('Completed 32 seeds',flush=True)


if __name__=='__main__':
    run()
