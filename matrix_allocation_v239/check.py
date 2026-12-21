"""Optimization of the scalar work ratio, neutral reduction and checkpoint restart."""
from copy import deepcopy
import torch
from torch import nn
from optimizer import WorkMetric,allocate,PooledMetric
torch.manual_seed(545)
torch.set_num_threads(1)
a,b = torch.rand(2,1000,dtype=torch.double)
q = allocate(a,b,.25,8.)
assert ((q>=.125)&(q<=8.)).all()
for r in torch.linspace(.125,8,100):
    assert (((a*q-.25*b)**2)<=((a*r-.25*b)**2)+1.e-10).all()
assert allocate(a*0.,b*0.,.25,8.).eq(1.).all()
for structured in [False,True]:
    net = nn.Sequential(nn.Linear(24,24),nn.Tanh(),nn.Linear(24,7))
    if structured:
        with torch.no_grad():
            net[0].weight.copy_(torch.randn(24,5)@torch.randn(5,24))
    twin = deepcopy(net)
    op = WorkMetric(net.parameters(),prior=80.,span=2)
    ref = PooledMetric(twin.parameters(),prior=80.,span=2)
    for t in range(3):
        for k in range(9):
            x = torch.randn(10,24)
            for model,o in [(net,op),(twin,ref)]:
                o.zero_grad()
                model(x).square().mean().backward()
                o.step()
            if not structured:
                assert all(torch.equal(p,q) for p,q in zip(net.parameters(),twin.parameters(),strict=True))
            if k==4:
                restored = WorkMetric(net.parameters())
                restored.load_state_dict(deepcopy(op.state_dict()))
                op = restored
        stats = op.finish_task()
        ref.finish_task()
        a = stats["allocation"]
        assert abs(a["assigned_structured"]+a["work_free"]-stats["totals"]["work"])<1.e-5
print("Optimal gain, neutral reduction, first-order work and state passed.")
