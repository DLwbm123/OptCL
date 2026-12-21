"""Check shape-exchangeability, outlier protection and exact state reuse."""
from copy import deepcopy
import torch
from torch import nn
from optimizer import PooledMetric
from matrix_split_v230.optimizer import structure

torch.manual_seed(3413)
torch.set_num_threads(1)
def feature():
    return nn.Parameter(torch.randn(48,4)@torch.randn(4,64))
a,b,c = feature(),feature(),nn.Parameter(torch.randn(48,64))
d = nn.Parameter(torch.empty(10,64).uniform_(-.4,.4))
v = nn.Parameter(torch.zeros(12))
params = [a,b,c,d,v]
x = PooledMetric(params,prior=80.)
y = PooledMetric(reversed(params),prior=80.)
for p in params:
    torch.testing.assert_close(x.state[p]["score"],y.state[p]["score"])
    assert 0.<=x.state[p]["score"]<1.
assert x.state[c]["score"]>0.9 and x.state[d]["score"]<.01
assert x.state[c]["score"]>=structure(c)/(structure(c)+.125)
for t in range(2):
    for _ in range(4):
        for p in params:
            p.grad = torch.randn_like(p)
        x.step()
    backup = [nn.Parameter(p.detach().clone()) for p in params]
    clone = PooledMetric(backup)
    clone.load_state_dict(deepcopy(x.state_dict()))
    for p,q in zip(params,backup,strict=True):
        p.grad = q.grad = torch.randn_like(p)
    x.step()
    clone.step()
    assert all(torch.equal(p,q) for p,q in zip(params,backup,strict=True))
    x.finish_task()
print("Single-block, outlier, permutation and restart checks passed.")
