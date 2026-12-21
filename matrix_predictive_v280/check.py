"""Offline fit and one-step lag, sign, shape changes, exact bypass and resume."""
import math
import torch
from copy import deepcopy
from torch import nn
from optimizer import fit,PredictiveMetric,AdaptiveMetric,unit

torch.manual_seed(18173)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
for trust in (.25,1.,4.):
    h=torch.rand(127)
    u=2.*torch.rand(127)-1.
    h[:3]=0.
    weights=.96875**torch.arange(126,-1,-1)
    r=fit((weights*h.square()).sum(),(weights*h*u).sum(),trust)
    def loss(x):
        return (weights*((u-h*x).square()+trust*(h*(x-1.)).square())).sum()
    for x in torch.linspace(.25,1.,501):
        assert loss(r)<=loss(x)+1.e-11
zero=torch.tensor(0.)
one=torch.tensor(1.)
assert fit(zero,zero,1.)==fit(one,one,1.)==1.
assert fit(one,-one,1.)==.25
assert fit(one,zero,1.)==.5

for enabled in (False,True):
    initial=nn.Sequential(nn.Linear(7,13),nn.Tanh(),nn.Linear(13,1))
    restored=deepcopy(initial)
    reference=deepcopy(initial)
    params=dict(condition=False,predict=enabled)
    opt=PredictiveMetric(initial.parameters(),**params)
    ref=AdaptiveMetric(reference.parameters(),condition=False)
    clone=PredictiveMetric(restored.parameters(),**params)
    for j in range(3):
        hist=[]
        for i in range(24):
            x,y=torch.randn(11,7),torch.randn(11,1)
            w=initial[0].weight
            before=w.clone().detach()
            for net,s in ((initial,opt),(restored,clone),(reference,ref)):
                s.zero_grad()
                (net(x)-y).square().mean().backward()
                s.step()
            assert all(torch.equal(p,q) for p,q in zip(initial.parameters(),restored.parameters()))
            if j==0 or not enabled:
                assert all(torch.equal(p,q) for p,q in zip(initial.parameters(),reference.parameters()))
            if j and enabled:
                p=opt.state[w]
                t=unit(w.grad)
                d=unit(w.detach()-before)
                assert (t*d).sum()<=1.e-10
                hist.append((t.clone(),d.clone()))
                aa=ab=0.
                for (g,z),(g2,_) in zip(hist,hist[1:]):
                    val=max(0.,-float((g*z).sum()))
                    aa=.96875*aa+val**2
                    ab=.96875*ab-val*float((g2*z).sum())
                assert max(abs(float(p["regression"][k])-x) for k,x in enumerate((aa,ab)))<1.e-10
            if i==9:
                clone=PredictiveMetric(restored.parameters())
                clone.load_state_dict(deepcopy(opt.state_dict()))
        stats=opt.finish_task()
        ref.finish_task()
        clone.finish_task()
        assert len(stats["predict"])==(2 if j and enabled else 0)
        for line in stats["predict"]:
            assert line[0]==24 and max(line[-3:])<1.e-8
        assert all("regression" not in x and "previous_direction" not in x for x in opt.state.values())
print("discounted regression against direct history, three objectives, 144 steps, 6 restores pass")
