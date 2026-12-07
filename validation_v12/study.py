"""Run one seed shard. Use an empty result directory and RUN_PART=0 or 1."""
import csv
import gzip
import json
import math
import os
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'partial_v11'))
import run as previous
from observer import Partial


class Joint(Partial):
    def validation_risk(self,z,e,q):
        target=self.cov @ self.coordinate
        # Batched least squares in the supported one- or two-dimensional space.
        half_z=z.reshape(2,-1,z.size(1))
        half_e=e.reshape(2,-1,e.size(1))
        slopes=torch.linalg.pinv(half_z) @ half_e
        left,right=target @ slopes
        return float(left @ right)/(2*e.size(1))


class OldWindows:
    def __init__(self,data):
        self.x,self.y,_,self.axes,self.teacher,_=data
        self.window=None
        self.rows=[]

    def __call__(self,t,w,mem):
        phase=t%12
        if phase not in (8,9,10,11,0):
            return
        if phase==0:
            if self.window is not None:
                r=self.window
                r['stored']=int(mem.u.size(1)>r['slots_before'])
                r['post_risk']=self.true_risk(w)
                r['mean_risk']=sum(self.risks)/len(self.risks)
                r['last_pre_risk']=self.risks[-1]
                self.rows.append(r)
                self.window=None
            return
        if mem.candidate is None or mem.u.size(1)==2:
            return
        if phase==8:
            self.direction=mem.candidate[:,0]
            self.overlap=self.axes[:2] @ self.direction
            self.risks=[]
            self.window=dict(step=t+4,slots_before=mem.u.size(1),
                             strong_overlap=float(self.overlap[0]**2))
        self.risks.append(self.true_risk(w))
        if phase==11:
            x=self.x[t]
            rem=x if not mem.u.size(1) else x-(x @ mem.u) @ mem.u.T
            z=rem @ mem.basis
            q=z @ mem.coordinate
            value=mem.validation_risk(z,x @ w.T-self.y[t],q)
            mean=mem.mean+value/4
            se=math.sqrt(max(0.,mem.squares+value*value-4*mean*mean)/12)
            self.window.update(upper=mean+2*se,
                               energy_ok=int(mem.energy+float(q.square().mean())/4>=.5*mem.expected))

    def true_risk(self,w):
        a,b=self.overlap
        err=w @ self.direction-(a*self.teacher[0]+10*b*self.teacher[1])
        return float(.5*err.square().mean()/(a*a+100*b*b))


def main():
    if any(Path.cwd().iterdir()):
        raise SystemExit('Use a fresh output directory')
    torch.set_num_threads(1)
    part=int(os.environ['RUN_PART'])
    assert part in (0,1)
    device=torch.device('cuda:0')
    previous.H=1536
    with open('runtime.json','x') as f:
        json.dump(dict(physical_gpu=6+part,gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda),f)
    with open('evaluation.csv','x',newline='') as out, open('windows.csv','x',newline='') as log, gzip.open('curves.csv.gz','xt',newline='',compresslevel=2) as trace:
        cw=csv.writer(trace)
        cw.writerow(('seed','arm','step','Lu','Lw','Lnew','slots'))
        writer=windows=None
        for seed in range(90000+part,90064,2):
            data=previous.stream(seed,'main',96,device)
            arms=['adam','marginal','joint']
            random.Random(seed).shuffle(arms)
            for arm in arms:
                cls=Joint if arm=='joint' else Partial
                method='adam' if arm=='adam' else 'white'
                row,curve=previous.trial(data,seed,'main',96,method,horizon=1024,partial_cls=cls)
                row['arm']=arm
                if writer is None:
                    writer=csv.DictWriter(out,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                cw.writerows((seed,arm,*point) for point in curve)
                if arm=='adam':
                    continue
                audit=OldWindows(data)
                replay,_=previous.trial(data,seed,'main',96,'white',horizon=0,partial_cls=cls,audit=audit)
                for key in ('Lu_switch','Lw_switch','u_coverage','w_coverage'):
                    assert math.isclose(row[key],replay[key],abs_tol=1e-10)
                expected=[e for e in json.loads(row['promotions']) if e[0]<=96]
                assert expected==json.loads(replay['promotions'])
                assert [e[0] for e in expected]==[r['step'] for r in audit.rows if r['stored']]
                for r in audit.rows:
                    assert r['stored']==int(r['energy_ok'] and r['upper']<=.0025)
                    record=dict(seed=seed,arm=arm,**r)
                    if windows is None:
                        windows=csv.DictWriter(log,fieldnames=record)
                        windows.writeheader()
                    windows.writerow(record)
            out.flush()
            log.flush()
    print('Complete',flush=True)


if __name__=='__main__':
    main()
