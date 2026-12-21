"""Solve with an independent auxiliary variable and check actual writeback errors."""
import math
from copy import deepcopy
import torch
from torch import nn
from optimizer import ExpansionMetric,AdaptiveMetric,solve


def reference(w,g,target,strength):
    m=w.size(0)
    c=torch.eye(m)-torch.ones(m,m)/m
    v=c@w
    r=torch.maximum(v.norm(dim=1),v.norm()/math.sqrt(m))
    d=target-g*(target*g).sum().clamp_min(0.)/g.square().sum().clamp_min(1.e-30)
    # Alternate a row-ball projection and a dense linear constrained solve.
    h=torch.linalg.inv(torch.eye(m)+strength*c)
    u=h@g
    b=v
    for _ in range(350):
        p=h@(d+strength*c@(b-v))
        x=p-u*(g*p).sum().clamp_min(0.)/(u*g).sum().clamp_min(1.e-30)
        a=v+c@x
        new=a*(r/a.norm(dim=1).clamp_min(1.e-30)).clamp_max(1.)[:,None]
        if (new-b).norm()<1.e-13:
            return x
        b=new
    raise ArithmeticError("reference convergence")


torch.manual_seed(46468)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
accepted,shortfall=0,0
worst=0.
for m,n in ((3,2),(8,6),(10,32),(15,5)):
    for i in range(24):
        w,g,t=torch.randn(3,m,n)
        t*=.15
        if i%5==0:
            g.zero_()
        if i%7==0:
            w.zero_()
        want=reference(w,g,t,4.)
        d=t-g*(g*t).sum().clamp_min(0.)/g.square().sum().clamp_min(1.e-30)
        x,a=solve(w,g,t,4.,26,.001)
        assert a[1]
        err=((w+x-w)-want).norm()/d.norm()
        assert err<=a[10]+1.e-10
        assert max(a[-2:])<1.e-10
        worst=max(worst,float(err))
        accepted+=1
        alt,f=solve(w,g,t,4.,0,1.e-6)
        if not f[1]:
            shortfall+=1
            assert torch.equal(alt,t)
print("independent exact solves",accepted,"worst difference",worst,"short fallbacks",shortfall)
assert shortfall>50
for strength in (0.,4.):
    a=nn.Linear(12,5)
    b,c=deepcopy(a),deepcopy(a)
    opt=ExpansionMetric(a.parameters(),stiffness=strength)
    alt=ExpansionMetric(b.parameters(),stiffness=strength)
    base=AdaptiveMetric(c.parameters())
    for j in range(3):
        for t in range(32):
            x,y=torch.randn(8,12),torch.randint(5,(8,))
            for net,o in ((a,opt),(b,alt),(c,base)):
                o.zero_grad()
                nn.functional.cross_entropy(net(x),y).backward()
                o.step()
            assert all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters()))
            if not j or not strength:
                assert all(torch.equal(p,q) for p,q in zip(a.parameters(),c.parameters()))
            if t==11:
                alt=ExpansionMetric(b.parameters())
                alt.load_state_dict(deepcopy(opt.state_dict()))
        info=opt.finish_task()
        alt.finish_task()
        base.finish_task()
        assert len(info["expansion"])==int(j>0 and strength>0)
print("192 steps, six restores and conditional activation")
