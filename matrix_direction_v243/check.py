"""Verify the constrained nearest point and recover the v230 trainer exactly."""
import torch
from torch import nn
from copy import deepcopy
from optimizer import DirectionControl,SplitMetric,matched
torch.set_num_threads(1)
torch.manual_seed(7081)
err = []
for _ in range(64):
    y,d,g = torch.randn(3,7,5,dtype=torch.double)
    z,fallback = matched(y,d,g)
    err.extend([float((z.norm()-d.norm()).abs()),abs(float((g*(z-d)).sum()))])
    assert (z-y).norm()<=(d-y).norm()+1.e-12 and not fallback
    q,failed = matched(g,d,g)
    assert failed and torch.equal(q,d)
    q,failed = matched(y,d,g*0.)
    assert abs(float(q.norm()-d.norm()))<1.e-11
assert max(err)<1.e-11
params = [nn.Parameter(torch.randn(8,12)),nn.Parameter(torch.zeros(8)),
          nn.Parameter(torch.randn(8,4,3,3))]
twin = deepcopy(params)
orig = SplitMetric(twin,span=3)
op = DirectionControl(params,match=False,span=3)
for _ in range(3):
    for k in range(15):
        for p,q in zip(params,twin,strict=True):
            p.grad = q.grad = torch.randn_like(p)
        op.step()
        orig.step()
        assert all(torch.equal(p,q) for p,q in zip(params,twin,strict=True))
    op.finish_task()
    orig.finish_task()
for p in op.param_groups:
    p["match"] = True
for p in params:
    p.grad = torch.randn_like(p)
op.step()
q = op.finish_task()["matching"]
assert q["matched"]==2 and q["max_length"]<1.e-3 and q["max_work"]<1.e-3
print("Nearest step, collinearity, zero cases, exact v230 reduction and writeback passed",max(err))
