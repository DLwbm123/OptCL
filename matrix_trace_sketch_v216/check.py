"""Exercise the grouped history with a selected epoch and a replaced tensor."""
import json
from pathlib import Path
import torch
from torch import nn
from trial import Grouped,TrainerAdapter


def validation_test():
    torch.manual_seed(440)
    plan={"rate":.1,"target":.0002}
    mock=TrainerAdapter.__new__(TrainerAdapter)
    net=nn.Sequential(nn.Linear(12,19),nn.Tanh(),nn.Linear(19,5))
    mock.model=net
    mock.best=float("inf")
    mock.best_step=0
    mock.private=True
    mock.op=Grouped(list(net.parameters()),0,plan,"total",2,{})
    for i in range(4):
        net.zero_grad()
        logits=net(torch.randn(3,12))
        nn.functional.cross_entropy(logits,torch.tensor([2,1,0])).backward()
        mock.op.step(.1)
        if i%2:
            mock.validation(i)
    a=mock.selected
    b=mock.op.snapshot()
    p=net[0].weight
    assert mock.best_step==2 and not torch.equal(a[id(p)][1],b[id(p)][1])
    assert mock.op.finish()["steps"]==4
    shared=Grouped(list(net.parameters()),1,plan,"total",2,b)
    assert all(x.prior is not None for x in shared.rules)
    net[2]=nn.Linear(19,5)
    current=Grouped(list(net.parameters()),1,plan,"total",2,a)
    assert torch.equal(current.rules[0].prior[0],a[id(p)][1])
    assert current.rules[1].prior is None
    return dict(steps=4,selected=2,shared=2,private=1,replaced_tensor_has_no_history=True)


from trace_rule import Block,outer,tr


def test(mode):
    torch.manual_seed(8783)
    errors=[]
    for m,n in ((9,5),(5,11),(1,9),(4,13)):
        w=torch.randn(3,m,n,dtype=torch.float64)
        axis=torch.randn(3,n,dtype=w.dtype)
        axis=axis/axis.norm(dim=1,keepdim=True)*.7
        diag=torch.rand_like(axis)
        diag=diag/diag.sum(-1,keepdim=True)*3+axis.square()
        h=torch.diag_embed(diag-axis.square())+outer(axis,axis)
        if m==4:
            # A repeated line with no diagonal residual.
            h=outer(axis,axis)
            diag=axis.square()
        prior=torch.cat([diag,axis],dim=1)
        rule=Block(w,mode,11,prior)
        price=rule.price.unsqueeze(-1)
        eye=torch.eye(n,dtype=w.dtype).expand(3,-1,-1)
        b=tr(rule.outward(eye))  # outward(X) applies X B transpose
        metric=eye+price*h
        errors.extend([float((b@tr(b)-torch.linalg.inv(metric)).abs().max()),
                       float(((h@torch.linalg.inv(metric)).diagonal(dim1=-2,dim2=-1).sum(-1)-.03).abs().max())])
        risk=h if mode=="total" else outer(axis,axis)
        start=w.clone()
        for i in range(11):
            g=torch.randn_like(w) if i else torch.zeros_like(w)
            old=w
            current=w-start
            err=rule.residual(w)-current@risk
            errors.append(float(err.abs().max()))
            w,stats=rule.update(w,g,.1,.1,.0002)
            step=w-old
            movement=(step*((2*current+step)@risk)).sum((-1,-2))
            errors.extend([float((movement-stats[:,-1]).abs().max()),
                           float(stats[:,7].max().clamp_min(0)),float((-stats[:,4].min()).clamp_min(0))])
        assert rule.worst<1.e-9 and rule.actual<1.e-9 and rule.rounding<=1.01
    assert max(errors)<1.e-9
    return max(errors)


if __name__=="__main__":
    torch.set_num_threads(1)
    p=dict(restore=validation_test(),errors={k:test(k) for k in ("total","line")})
    Path("checks.json").write_text(json.dumps(p,indent=2)+"\n")
    print(p)
