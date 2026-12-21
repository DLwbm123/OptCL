"""Verify the ball-constrained leader, inactive branch and resumption."""
import torch
from torch import nn
from copy import deepcopy
from optimizer import DualMetric,leader
from matrix_pool_v236.optimizer import PooledMetric

torch.set_num_threads(1)
torch.manual_seed(6401)
err = []
for i in range(50):
    x = torch.randn(8,9,15,dtype=torch.double)
    x -= x.mean(1,keepdim=True)
    a = x.sum(0)
    e = x.square().sum()
    mult = .5 if i%2 else 2.5
    z,n,b = leader(a,e,2.,mult)
    dual = ((n-b)/2.).clamp_min(0.)
    err.append(float((a+(b/2.+dual)*z).abs().max()))
    assert z.norm()<=2.+1.e-10 and z.mean(0).norm()<1.e-10
    assert abs(float(dual*(z.norm()-2.)))<1.e-10
    u,_,_ = leader(a*9,e*81,2.,mult)
    torch.testing.assert_close(z,u)
assert max(err)<1.e-12
a = torch.zeros(5,6)
assert not leader(a,a.square().sum(),2.,2.5)[0].count_nonzero()

for weight in (0.,1.):
    model = nn.Sequential(nn.Linear(40,48),nn.Tanh(),nn.Linear(48,10))
    with torch.no_grad():
        model[0].weight.copy_(torch.randn(48,3)@torch.randn(3,40))
    twin = deepcopy(model)
    op = DualMetric(model.parameters(),weight=weight,span=3)
    orig = PooledMetric(twin.parameters(),span=3)
    for t in range(2):
        for i in range(15):
            x,y = torch.randn(18,40),torch.randint(10,(18,))
            for m,o in ((model,op),(twin,orig)):
                o.zero_grad()
                nn.functional.cross_entropy(m(x),y).backward()
                o.step()
            if i==6:
                restored = DualMetric(model.parameters())
                restored.load_state_dict(deepcopy(op.state_dict()))
                op = restored
        data = op.finish_task()
        orig.finish_task()
        if weight==0.:
            assert all(torch.equal(a,b) for a,b in zip(model.parameters(),twin.parameters(),strict=True))
        if t==0:
            assert len(data["dual"])==1 and data["dual"][0][1]>=weight*14.95
        else:
            assert "dual" not in data
        assert all("total" not in s for s in op.state.values())
print("Optimality, scaling, activation, zero reduction, resume and task rollover passed",max(err))
