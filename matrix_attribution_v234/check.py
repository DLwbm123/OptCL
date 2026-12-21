"""Compare one-step local progress and length on synthetic dense matrices."""
import copy
import torch
from optimizer import Control, length_matched, descent
from matrix_split_v230.optimizer import factors, sketch
torch.manual_seed(1705)
torch.set_num_threads(1)
for m,n in [(18,12),(9,21),(1,15),(8,1)]:
    g,p = torch.randn(2,m,n,dtype=torch.double)
    a,b,_ = sketch(p,g*.2,4)
    ref = factors(a,b,128.,p)
    x,y,_,_ = length_matched(p,g,ref)
    torch.testing.assert_close(x.norm(),y.norm())
    u,_ = descent(p,g,None)
    torch.testing.assert_close(x/x.norm(),u/u.norm())
    assert (g*x).sum() <= 1.e-9

net = torch.nn.Sequential(torch.nn.Linear(18,24),torch.nn.Tanh(),torch.nn.Linear(24,10))
opt = Control(net.parameters(),length_only=True,span=3)
for stage in range(4):
    for k in range(12):
        opt.zero_grad()
        net(torch.randn(10,18)).square().mean().backward()
        opt.step()
    r = opt.finish_task()
    assert r["length"]["matched"] == (24 if stage else 0)
    assert r["length"]["peak_error"] < 1.e-4
print("Length and unprotected direction match at the same local state.")
