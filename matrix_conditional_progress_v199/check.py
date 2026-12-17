"""Check sign convention, descent and the observed matrix arithmetic on random networks."""
from types import SimpleNamespace as Args
from pathlib import Path
import json
import torch
from torch import nn
from conditional import Matrix,solve,inputs,inner,tr
from progress import solve as unconstrained
from shift import solve as passive
from geometry import Metric


def single(rule):
    torch.manual_seed(233)
    model=nn.Sequential(nn.Conv2d(3,6,3,padding=1),nn.BatchNorm2d(6),nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),nn.Flatten(),*[nn.Linear(6,6) for _ in range(21)])
    for p in model:
        if isinstance(p,nn.Linear):
            nn.init.orthogonal_(p.weight)
    state=Args(job=[3,3,0,83101,1],task=Args(n_chunks=3),info=dict(train=[32,32]),batches=4,
               plan=dict(epochs=1,rate=.1,target=.0002,audit=[2]),rule=rule)
    bank=None
    checks=[]
    for stage in (0,1):
        opt=Matrix(model,state.task,state,stage,bank)
        for _ in range(4):
            v=model(torch.randn(8,3,5,5)).sum()
            if stage:
                v=v+model(torch.randn(3,3,5,5)).square().mean()
            opt.zero_grad()
            v.backward()
            opt.step()
        record=opt.finish()
        bank=state.bank
        assert record["optimizer_history"]==0
        if stage:
            assert record["checks"]["violation"]<1.e-4 and opt.probe.norm()>0
            checks.append(record["checks"]["violation"])
    return dict(rule=rule,errors=checks)


def theorem():
    torch.manual_seed(18)
    tests=[]
    for m,n in [(5,9),(12,7)]:
        w=torch.randn(256,m,n,dtype=torch.float64)
        g=torch.randn_like(w)
        a,b=torch.randn(2,256,n,dtype=w.dtype)
        history=(torch.zeros_like(w[:,:,0]),torch.zeros_like(a))
        # Include collinear, opposite, zero and nearly repeated inputs.
        b[0]=2*a[0]
        b[1]=-a[1]
        b[2]=a[2]
        a[3].zero_()
        b[4].zero_()
        b[5]=2*a[5]+1.e-5*b[5]
        r,k,h,e=inputs(w,a,b,history)
        assert not h.any() and (e[:5]<1.e-12).all()
        r,k,h,e=inputs(w,a,b,history)
        metric=Metric("cpu",g.dtype)
        scale=36**(-.5)
        z0=passive(g,-r,0.,metric)[0]
        left=lambda x:tr(x) if m>n else x
        A=metric(left(g))
        def cos(x,q):
            d=inner(left(x),torch.linalg.solve(A,left(x)))
            return inner(x,q)/(d*inner(left(q),A@left(q))).sqrt().clamp_min(1.e-20)
        first=unconstrained(g,r,h*e,scale,metric)[0]
        for shield in (False,True):
            x,stats=solve(g,r,k,h,e,scale,metric,shield)
            main=cos(x,g)
            signed=cos(x,r)
            harm=cos(x,k)-cos(z0,k)
            if not shield:
                assert torch.allclose(x,first,atol=1.e-9)
            else:
                assert harm.max()<1.e-8 and int(stats[:,15].sum())>10
            assert (main>0.).all() and torch.allclose(inner(x,x),torch.ones_like(h))
            assert torch.allclose(main,stats[:,12,None,None],atol=1.e-9)
            assert (signed>=stats[:,9,None,None]-1.e-8).all()
            assert torch.allclose(signed,stats[:,11,None,None],atol=1.e-9)
            tests.append(dict(shape=[m,n],shield=shield,bind=int(stats[:,15].sum()),
                       excess=float(harm.max()),minimum=float(main.min()),
                       deviation=float((main-stats[:,12,None,None]).abs().max())))
        for z in (-r,torch.zeros_like(g)):
            x,_=solve(z,r,k,h,e,scale,metric,True)
            assert (x==0).all()
    return tests


if __name__=="__main__":
    z=dict(networks=list(map(single,["angle","shield"])),formula=theorem())
    Path("checks.json").write_text(json.dumps(z,indent=2)+"\n")
    print(z)
