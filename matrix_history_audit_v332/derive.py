"""Deterministic calculations for the metric and projection audit. No datasets."""
import csv
from fractions import Fraction as F
import json
import math
from pathlib import Path
import signal
from statistics import mean
import sys

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
if __name__=="__main__":signal.alarm(120)
import torch
from matrix_evidence.optimizer import ContinualMatrix, factors, solve, sketch


def schedule(span):
    n, warm = 64, math.ceil(.03*64)
    rate=[j/warm if j<warm else .5*(1+math.cos(math.pi*(j-warm)/(n-warm))) for j in range(n)]
    sign=[1-2*((j//span)%2) for j in range(n)]
    plus=sum(w for w,t in zip(rate,sign) if t>0)
    minus=sum(rate)-plus
    raw=(plus-minus)/sum(rate)
    center=sum(t*w for t,w in zip(sign,rate))/sum(rate)
    q=sum((t-center)*w for t,w in zip(sign,rate))/sum(rate)
    assert abs(q)<1e-14 and sum(sign)==0
    mass=(1-raw*raw)/(1+raw*raw)
    d=torch.zeros(8,8,dtype=torch.float64)
    d[0,0]=sum(rate)
    hist=sketch(d,raw*d,8)[-1]
    assert max(abs(float(x)-mass) for x in hist[:2])<1e-12
    return dict(span=span,positive=plus,negative=minus,R_over_D=raw,
                original_mass=mass,rate_centered_mass=(1-q*q)/(1+q*q))


def quadratic(a,curvature):
    p=torch.nn.Parameter(torch.zeros(8,8,dtype=torch.float64))
    opt=ContinualMatrix([p],lr=.1,condition=True,coefficient=.5)
    positions=[]
    for _ in range(640):
        opt.zero_grad(set_to_none=True)
        loss=.5*(curvature*(p[0,0]-a)**2+.01*(p[1,1]-3)**2)
        loss.backward()
        opt.step()
        positions.append((float(p.detach()[0,0]),float(p.detach()[1,1])))
    d=p.detach().clone()
    r=opt.state[p]["contrast"].clone()
    assert opt.state[p]["balance"]==0 and opt.state[p]["scale"]==1
    opt.finish_task()
    f,h=(opt.state[p][x] for x in ("left","right"))
    coeff=factors(f,h,128,d)
    axes=[]
    for i,lam in enumerate((curvature,.01)):
        e=torch.zeros_like(d)
        e[i,i]=1
        left=float(f.double()[i].square().sum())
        right=float(h.double()[i].square().sum())
        ratio=float(solve(e,coeff).norm())
        assert abs(ratio-1/(1+128*(left+right)))<2e-6
        axes.append(dict(index=i+1,curvature=lam,D=positions[-1][i],R=r[i,i].item(),
                         left=left,right=right,relative_step=ratio,
                         crossings=sum((x[i]-a)*(y[i]-a)<0 for x,y in zip(positions,positions[1:])) if i==0 else 0))
    return dict(a=a,axes=axes),positions


def moments(m,n):
    d=m*n
    p2=F(m+n+1,d+2)
    p3=((m+n+2)*p2+1)/(d+4)
    p22=((m+n+1)*p2+4*p3)/(d+6)
    variance=p22/p2**2-1
    assert variance==F(4*(m-1)*(n-1)*(m+2)*(n+2),(m+n+1)**2*(d+4)*(d+6))
    return dict(m=m,n=n,sd=math.sqrt(variance),cutoff=4/math.sqrt(d),
                multiples=4/math.sqrt(d*variance),rank1_fraction=(m+n-1)/d)


def decompose():
    result=[]
    with (root.parent/"matrix_evidence"/"fixed_streams.csv").open() as f:
        data=[r for r in csv.DictReader(f) if r["row_bound"]=="0" and r["paired"]=="1"]
    assert len(data)==14
    for setting,model in sorted({(r["setting"],r["model"]) for r in data}):
        subset=[r for r in data if (r["setting"],r["model"])==(setting,model)]
        tasks={"PACS":4,"current_only":10,"external_DER++":5}[setting]
        alpha=(tasks-1)/tasks
        def avg(key):
            return mean(float(r["delta_"+key]) for r in subset)
        for r in subset:
            assert abs(float(r["delta_ap"])-float(r["delta_learn"])+alpha*float(r["delta_old_drop"]))<2.e-6
        result.append(dict(setting=setting,model=model,n=len(subset),ap=avg("ap"),
                           acquisition=avg("learn"),retention=-alpha*avg("old_drop"),
                           last=avg("last"),old_drop=avg("old_drop")))
    return result


if __name__=="__main__":
    torch.set_num_threads(1)
    inactive,t1=quadratic(0,100.)
    low,t2=quadratic(0,1.e-4)
    assert t1==t2 and inactive["axes"][0]["left"]==0
    moving,_=quadratic(.0014,100.)
    result=dict(schedule=[schedule(k) for k in (32,16,8,4,2,1)],
                same_trajectory=t1==t2,quadratic=[inactive,low,moving],
                shapes=[moments(m,n) for m,n in [(4,4096),(4,11008),(10,512),(512,512)]],
                paired=decompose())
    body=json.dumps(result,indent=2,allow_nan=False)+"\n"
    assert len(body.encode()) < 1000000
    (root/"audit.json").write_text(body)
    print(body)
