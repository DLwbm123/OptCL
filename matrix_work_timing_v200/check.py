"""Check sign convention, descent and the observed matrix arithmetic on random networks."""
from types import SimpleNamespace as Args
from pathlib import Path
import json
import torch
from torch import nn
from timing import Matrix,solve,direction,inner,rank_weight
from progress import solve as endpoint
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
    torch.manual_seed(299)
    w=-torch.ones(1,3)
    ranks=[float(rank_weight(torch.tensor([[[float(j)]]]),w)) for j in [1,2,1,0,3]]
    assert max(abs(x-y) for x,y in zip(ranks,[.5,1/3,2/3,1.,0.],strict=True))<1.e-6
    tests=[]
    for m,n in [(5,8),(12,6)]:
        w=torch.randn(128,m,n,dtype=torch.float64)
        a,b=torch.randn(2,128,n,dtype=w.dtype)
        memory=(torch.zeros_like(w[:,:,0]),torch.zeros_like(a))
        r,_=direction(w,a,b,memory)
        r,h=direction(w,a,b,memory)
        g=torch.randn_like(w)
        metric=Metric("cpu",g.dtype)
        scale=36**(-.5)
        low=passive(g,-r,0.,metric)[0]
        high=endpoint(g,r,h,scale,metric)[0]
        windows=100.*torch.ones((len(g),36),dtype=g.dtype)
        windows[:,:12]=0
        slow,ss=solve(g,r,h,scale,metric,windows.clone(),True)
        fast,fs=solve(g,r,h,scale,metric,windows.clone(),False)
        assert torch.allclose(ss[:,14]+fs[:,14],torch.ones_like(ss[:,14]))
        x0,_=solve(g,r,h,scale,metric,torch.zeros_like(windows),True)
        x1,_=solve(g,r,h,scale,metric,100.*torch.ones_like(windows),True)
        assert torch.allclose(x0,low,atol=1.e-9) and torch.allclose(x1,high,atol=1.e-9)
        left=lambda x:x.transpose(-1,-2) if m>n else x
        A=metric(left(g))
        prod=lambda z,y:inner(left(z),torch.linalg.solve(A,left(y)))
        def angle(x,y):
            c=prod(x,y)/(prod(x,x)*prod(y,y)).sqrt()
            return c.clamp(-1.,1.).acos().flatten()
        error=angle(low,slow)+angle(low,fast)-angle(low,high)
        assert error.abs().max()<1.e-6
        for z,stats in ((slow,ss),(fast,fs)):
            assert (inner(z,g)>0).all() and (inner(z,r)>-1.e-9).all()
            assert (angle(low,z)-stats[:,17]).abs().max()<1.e-6
        for z in (-r,torch.zeros_like(g)):
            x,_=solve(z,r,h,scale,metric,windows,True)
            assert (x==0).all()
        tests.append(dict(shape=[m,n],angle_error=float(error.abs().max())))
    return dict(ranks=ranks,tests=tests)


if __name__=="__main__":
    z=dict(networks=list(map(single,["quiet","busy"])),formula=theorem())
    Path("checks.json").write_text(json.dumps(z,indent=2)+"\n")
    print(z)
