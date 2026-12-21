"""Check feasibility and both KKT conditions in the uncompressed dense metric."""
from copy import deepcopy
import torch
from torch import nn
from optimizer import ProgressMetric,SplitMetric,rotate,energy
from matrix_split_v230.optimizer import factors

torch.manual_seed(1351)
torch.set_num_threads(1)
errs = []
updated = 0
for i in range(256):
    p,g = torch.randn(2,9,14,dtype=torch.double)
    if i%13==0:
        p.zero_()
    if i%17==0:
        g.zero_()
    if i%19==0:
        p = -g
    if i%23==0:
        p = g
    l,r = [torch.linalg.qr(torch.randn(n,2,dtype=p.dtype)).Q*torch.rand(2,dtype=p.dtype) for n in p.shape]
    lam = (1.+i)*.5
    coeff = factors(l,r,lam,p)
    x,ref,pos,q,w,budget,limit,raw,target,active = rotate(p,g,coeff,.5)
    metric = lambda z:z+lam*(l@(l.T@z)+(z@r)@r.T)
    a = float((g*x).sum()+target)
    b = float(energy(x,l,r,lam)-budget)
    if active:
        updated += 1
        scale = ((budget*q-target.square())/(budget*q-w.square())).sqrt()
        gamma = 1./scale-1.
        dual = (target/scale+(pos-w))/q
    else:
        gamma,dual = 0.,pos/q
    assert gamma>=-1.e-9 and dual>=-1.e-9
    stationarity = (metric(x)*(1.+gamma)+dual*g-p).norm()
    errs.append(max(abs(a),abs(b),float(stationarity)))
assert max(errs)<1.e-9 and updated>32
print("KKT, rotated",updated,len(errs),max(errs))
for frac in (0.,.5):
    a = nn.Linear(16,8)
    b = deepcopy(a)
    op = ProgressMetric(a.parameters(),span=4,fraction=frac)
    ref = SplitMetric(b.parameters(),span=4)
    for t in range(3):
        for j in range(20):
            for u,v in zip(a.parameters(),b.parameters(),strict=True):
                u.grad = v.grad = torch.randn_like(u)
            op.step()
            ref.step()
            if frac==0. or t==0:
                assert torch.equal(a.weight,b.weight)
            if j==12:
                previous = deepcopy(op.state_dict())
                op = ProgressMetric(a.parameters())
                op.load_state_dict(previous)
        info = op.finish_task()
        ref.finish_task()
        if t:
            assert max(info["progress"][0][-2:])<.001
print("Baseline equality, writeback and reload passed")
