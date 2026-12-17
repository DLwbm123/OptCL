"""Validate the within-batch identity and the two-source training hooks."""
from pathlib import Path
import json
import copy
import torch
import torch.nn as nn
from population import Capture,common,average_input,solve,Operator
from geometry import Metric


def split(module,x):
    o=module(x)
    delta=torch.randn_like(o)
    full,=torch.autograd.grad(o,module.weight,delta)
    piece=common(module,average_input(module,x),delta)
    z=module(x-x.mean(0,keepdim=True))
    within,=torch.autograd.grad(z,module.weight,delta-delta.mean(0,keepdim=True))
    err=float((full-within-piece.view_as(full)).abs().amax())
    assert err<1.e-10
    return err


def checks():
    torch.manual_seed(1572)
    stats=[split(nn.Conv2d(3,9,3,stride=s,padding=1).double(),torch.randn(5,3,8,9,dtype=torch.double))
              for s in [1,2]]
    stats.append(split(nn.Linear(7,4).double(),torch.randn(5,3,7,dtype=torch.double)))
    first=nn.Sequential(nn.Conv2d(3,15,3,padding=1,bias=False),nn.BatchNorm2d(15),
                        nn.ReLU(inplace=True),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(15,8))
    ref=copy.deepcopy(first)
    buf=Capture(first)
    x,y=torch.randn(9,3,7,7),torch.randn(4,3,7,7)
    a=first(x)
    b=first(y)
    loss=a.square().sum()+.5*b.square().sum()
    loss.backward()
    features=ref[:5](x)
    z=ref[5](features)
    common_output=2*z.detach().sum(0)
    (z.square().sum()+.5*ref.train()(y).square().sum()).backward()
    for p,q in zip(first.parameters(),ref.parameters(),strict=True):
        assert torch.equal(p.grad,q.grad)
    for p,q in zip(first.buffers(),ref.buffers(),strict=True):
        assert torch.equal(p,q)
    assert torch.allclose(buf.values[first[5].weight],common_output[:,None]*features.detach().mean(0),atol=1.e-6)
    buf.consume()
    buf.close()
    audits=[]
    for k in [0.,.5]:
        for m,n in [(16,7),(7,25)]:
            x=torch.randn(5,m,n,dtype=torch.float64)
            h=x+.2*torch.randn_like(x)
            u,z=solve(x,h,k,Metric("cpu",x.dtype))
            assert z[:,7].max()<1.e-8 and z[:,4].min()>-1.e-8
            assert solve(x,x,k,Metric("cpu",x.dtype))[0].abs().max()==0.
            audits.append([float(z[:,7].max()),float(z[:,4].min())])
        first.zero_grad(set_to_none=False)
        op=Operator(first,1,dict(rate=.1,target=.0002,candidates={"test":k}),"test")
        for j in range(3):
            v=(first(torch.randn(8,3,8,8)).square().mean()+.5*first(torch.randn(5,3,8,8)).square().mean())
            first.zero_grad(set_to_none=False)
            v.backward()
            op.capture.consume()
            op.step(.1)
        assert op.finish()["violation"]<1.e-5
    return dict(split=stats,both_forwards=True,cone=audits)


if __name__=="__main__":
    audit=checks()
    Path("checks.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(audit)
