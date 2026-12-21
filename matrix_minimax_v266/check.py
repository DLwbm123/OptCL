"""Check the two-dimensional minimax optimum against angular search and general bounds."""
from copy import deepcopy
import torch
from torch import nn
from optimizer import middle,MinimaxMetric,SplitMetric


torch.manual_seed(2163)
torch.set_num_threads(1)
errs = []
angle = torch.arange(8192,dtype=torch.double)*(2*torch.pi/8192)
circle = torch.stack((angle.cos(),angle.sin()),1)
for i in range(160):
    p,d,g = torch.randn(3,3,1,dtype=torch.double)
    if i%20==0:
        g.zero_()
    elif i%20==1:
        p.copy_(g)
    elif i%20==2:
        d.copy_(-p)
    x,used,u,v,r,m = middle(p,d,g)
    assert torch.allclose(x.norm(),d.norm())
    assert torch.allclose((x*g).sum(),(d*g).sum())
    if not used:
        assert torch.equal(x,d)
        continue
    score = min((x*u).sum(),(x*v).sum())
    errs.append(abs(float(.5*r*m-score)))
    if g.norm()>0:
        q = torch.linalg.qr(g,mode="complete").Q[:,1:]
        values = circle@(q.T@torch.cat((u,v),dim=1))
        assert score+1.e-12>=r*values.amin(1).max()
    swap = middle(d,p,g)
    if swap[1]:
        torch.testing.assert_close(u,swap[3])
assert len(errs)==144 and max(errs)<1.e-12
for on in (False,True):
    a = nn.Linear(30,12)
    b = deepcopy(a)
    op = MinimaxMetric(a.parameters(),center=on,span=3)
    ref = SplitMetric(b.parameters(),span=3)
    for task in range(3):
        for i in range(18):
            for p,q in zip(a.parameters(),b.parameters()):
                p.grad = q.grad = torch.randn_like(p)
            op.step()
            ref.step()
            if not on or task==0:
                assert torch.equal(a.weight,b.weight)
            if i==7:
                tmp = MinimaxMetric(a.parameters())
                tmp.load_state_dict(deepcopy(op.state_dict()))
                op = tmp
        stats = op.finish_task()
        ref.finish_task()
        if task and on:
            line, = stats["center"]
            assert line[0]==18. and line[4]>0. and max(line[5:])<.001
print("Angular optimum, gradient work and matched norm, off path, reload",max(errs))
