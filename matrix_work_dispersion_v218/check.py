"""Check the scalar optimum, invariances, and a three-boundary training example."""
from pathlib import Path
import copy
import json
import torch
from torch import nn
from trial import Grouped
from fitstep import fitted,Previous


def solve(w,p):
    a,b,q,g,h,bad=fitted(w,p)
    assert not bad
    if not a:
        assert g==h==1.
        return float(g)
    loss=lambda s: ((s*p-w).square()/torch.where(w>0,w,1.)).sum()/a
    assert 0<g<=h+1.e-11 and abs(g*q-b)<1.e-11
    assert loss(g)<=min(loss(h),loss(g-.01),loss(g+.01))+1.e-11
    assert abs(loss(g)+g*b/a-1)<1.e-11
    return float(g)


def simulate(mode):
    torch.manual_seed(777)
    net=nn.Sequential(nn.Linear(5,13),nn.SiLU(),nn.Linear(13,13),nn.SiLU(),nn.Linear(13,3)).double()
    compare=copy.deepcopy(net)
    plan=dict(rate=.1,target=.0002,max_gain=50)
    bank,other={},{}
    biggest=0.
    for stage in range(3):
        if stage:
            net[-1]=nn.Linear(13,3).double()
            compare[-1]=copy.deepcopy(net[-1])
        opt=Grouped(list(net.parameters()),stage,plan,mode,3,bank)
        ref=Previous(list(compare.parameters()),stage,plan,"age" if mode=="age_fit" else "restore",3,other)
        for _ in range(3):
            for p,z in zip(net.parameters(),compare.parameters(),strict=True):
                p.grad=torch.randn_like(p)
                z.grad=p.grad.clone()
            opt.step(.1)
            ref.step(.1)
            err=max((p.detach()-z.detach()).abs().max().item() for p,z in
                    zip(net.parameters(),compare.parameters(),strict=True))
            if not stage:
                assert err==0.
            biggest=max(biggest,err)
        bank,x=opt.close()
        other,_=ref.close()
        assert x["carried"]==(2 if stage else 0)
        assert all(v<1.e-10 for k,v in x["limits"].items() if k!="peak_gain")
        b=x["budget"]
        assert abs(b["fit_loss"]+b["retained"]-1)<1.e-10
    assert biggest>1.e-6
    return dict(first_task_error=0,max_later_difference=biggest,last_step_checks=x["limits"])


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(21377)
    w=torch.ones(3,dtype=torch.double)
    p=torch.tensor([1.,.1,0.],dtype=w.dtype)
    assert solve(w,w/8.)==8.
    assert solve(0*w,0*w)==1.
    assert fitted(w,0*w)[-1] and fitted(0*w,p)[-1]
    for n in (1,5,50):
        for i in range(30):
            u=torch.rand(n,dtype=w.dtype)
            v=torch.rand_like(u)*u
            initial=solve(u,v)
            assert abs(initial-solve(u*9,v*9))<1.e-10
            assert abs(initial-solve(u.repeat(2)/2,v.repeat(2)/2))<1.e-10
    data=dict(random_sets=90,uniform_ratio_eighth=8.,heterogeneous=solve(w,p),
              heterogeneous_total_only=float(w.sum()/p.sum()),
              fit=simulate("fit"),age_fit=simulate("age_fit"))
    print(data)
    Path("checks.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
