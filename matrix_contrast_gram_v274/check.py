"""Verify the trust-cap optimum against a dense angular search."""
import math
import torch
from copy import deepcopy
from optimizer import ContrastMetric,AdaptiveMetric,turn,gradient,unit,inner

torch.manual_seed(111123)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
errs,active = [],0
for shape in ((3,1),(1,3)):
    for j in range(250):
        g,d,h = [torch.randn(shape) for _ in range(3)]
        angle = math.radians(15+15*(j%6))
        q,valid,move,theta = turn(g,d,h,angle)
        assert valid
        active += int(move)
        n = unit(g)
        p = inner(n,d)*n
        u = d-p
        e = unit(u)
        v = unit(torch.linalg.cross(n.flatten(),e.flatten(),dim=0)).view_as(g)
        angles = torch.linspace(-angle,angle,2049).view(-1,1,1)
        grid = p+u.norm()*(angles.cos()*e+angles.sin()*v)
        cost = (h*grid).sum((1,2)).clamp_min(0.)
        assert inner(h,q).clamp_min(0.)<=cost.min()+1.e-11
        good = grid[cost<=inner(h,q).clamp_min(0.)]
        if len(good)>0:
            assert (q-d).norm()<=(good-d).flatten(1).norm(dim=1).min()+1.e-10
        assert inner(q-p,u)>=math.cos(angle)*u.square().sum()-1.e-11
        errs.extend([float((q-d).flatten().dot(g.flatten()).abs()),float((d.norm()-q.norm()).abs())])
assert max(errs)<1.e-11
print("500 spherical-cap checks, active, max norm/work error",active,max(errs))

for m,n in ((4,12),(10,10),(14,4)):
    w = torch.randn(m,n,requires_grad=True)
    s,a = gradient(w)
    b, = torch.autograd.grad(s,w)
    assert (b-4.*a/(w-w.mean(0)).norm()).norm()<1.e-12
    for h in (a,torch.zeros_like(a)):
        d = torch.randn_like(a)
        x,*_ = turn(d,d,h,1.)
        assert torch.equal(x,d)

for use in (0.,30.):
    net = torch.nn.Linear(13,6)
    other = deepcopy(net)
    proposed = ContrastMetric(net.parameters(),turn_degrees=use)
    prior = AdaptiveMetric(other.parameters())
    for stage in range(3):
        for i in range(25):
            x = torch.randn(18,13)
            y = torch.randint(6,(18,))
            for layer,opt in ((net,proposed),(other,prior)):
                opt.zero_grad()
                torch.nn.functional.cross_entropy(layer(x),y).backward()
                opt.step()
            if use==0. or stage==0:
                assert torch.equal(net.weight,other.weight)
            if i==13:
                resumed = ContrastMetric(net.parameters())
                resumed.load_state_dict(deepcopy(proposed.state_dict()))
                proposed = resumed
        data = proposed.finish_task()
        prior.finish_task()
        if use and stage:
            assert len(data["gram"])==1
            row = dict(zip(data["gram_fields"],data["gram"][0]))
            assert row["steps"]==25 and row["active"]>0
            assert all(v<1.e-10 for k,v in row.items() if k.startswith("peak_"))
        else:
            assert not data["gram"]
print("Derivative, degenerate, 150 updates, six mid-stage loads, inactive and first-stage checks passed")
