"""Check sign convention, descent and the observed matrix arithmetic on random networks."""
from types import SimpleNamespace as Args
from pathlib import Path
import json
import torch
from torch import nn
from progress import Matrix,solve,direction,inner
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
    torch.manual_seed(34)
    outputs=[]
    for m,n in [(4,8),(17,6)]:
        w=torch.randn(128,m,n,dtype=torch.float64)
        a,b=torch.randn(2,128,n,dtype=w.dtype)
        history=(torch.zeros_like(w[:,:,0]),torch.zeros_like(a))
        g=torch.randn_like(w)
        r,h=direction(w,a,b,history)
        assert not h.any()
        r,h=direction(w,a,b,history)
        assert torch.allclose(h,torch.ones_like(h))
        metric=Metric("cpu",g.dtype)
        x,_=solve(g,r,h,0.,metric)
        check,_=passive(g,-r,0.,metric)
        assert torch.allclose(x,check,atol=1.e-10)
        for scale in (36**(-.5),1800**(-.5)):
            x,stats=solve(g,r,h,scale,metric)
            swap=m>n
            left=lambda t:t.transpose(-1,-2) if swap else t
            A=metric(left(g))
            length=inner(left(x),torch.linalg.solve(A,left(x))).sqrt()
            cosine=lambda s:inner(x,s)/(length*inner(left(s),A@left(s)).sqrt())
            old,now=cosine(r),cosine(g)
            c=stats[:,10,None,None]
            t=stats[:,9,None,None]
            theory=torch.where(c>=t,1.,c*t+((1.-c.square())*(1.-t.square())).sqrt())
            assert torch.allclose(now,theory,atol=1.e-10) and (old>=t-1.e-10).all()
            assert torch.allclose(old,stats[:,11,None,None],atol=1.e-10)
            assert torch.allclose(now,stats[:,12,None,None],atol=1.e-10)
            assert (now>0).all() and torch.allclose(inner(x,x),torch.ones_like(h))
            outputs.append(dict(shape=[m,n],scale=scale,minimum=float(now.min()),
                                error=float((now-theory).abs().max())))
        for z in (-r,torch.zeros_like(g)):
            x,_=solve(z,r,h,.1,metric)
            assert (x==0).all()
        y,_=solve(g,torch.zeros_like(r),h,.1,metric)
        assert torch.allclose(y,passive(g,torch.zeros_like(r),0.,metric)[0])
    return outputs


if __name__=="__main__":
    z=dict(networks=list(map(single,["task","epoch"])),formula=theorem())
    Path("checks.json").write_text(json.dumps(z,indent=2)+"\n")
    print(z)
