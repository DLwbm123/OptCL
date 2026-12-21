"""Check a dense KKT reference, common-mode invariance and state transitions."""
import copy
import torch
from torch import nn
from optimizer import SymmetryMetric,compatible,insensitive

torch.manual_seed(71)
torch.set_num_threads(1)
worst = 0.
for m,n in [(4,12),(21,8),(2,31),(1,1)]:
    y,w,g = torch.randn(3,m,n,dtype=torch.double)
    for a,b in [(0.,0.),(.02,.7),(.3,40.)]:
        d,dual = compatible(y,w,g,a,b)
        h = torch.eye(m,dtype=w.dtype)*(1.+a)+torch.ones(m,m,dtype=w.dtype)*b/m
        p = torch.linalg.solve(h,w+y)-w
        q = torch.linalg.solve(h,g)
        truth = p-q*((g*p).sum().clamp_min(0.)/(g*q).sum())
        worst = max(worst,float((truth-d).abs().max()))
        torch.testing.assert_close(d,truth)
        assert (d*g).sum()<1.e-10
    gc = g-g.mean(0)
    if m>1:
        assert insensitive(gc.sum(0).square().sum(),gc.square().sum(),.002)>.9999
        y = -gc
        new,_ = compatible(y,w,gc,0.,.8)
        torch.testing.assert_close((new-y)*1.,(new-y).mean(0).expand_as(y))
        torch.testing.assert_close(((w+new).mean(0)),w.mean(0)/1.8)
        x = torch.randn(10,n,dtype=w.dtype)
        torch.testing.assert_close((x@(w+y).T).softmax(1),(x@(w+new).T).softmax(1))
    assert insensitive(g.new_zeros(()),g.new_zeros(()),.002)==0

models = [nn.Sequential(nn.Linear(16,16),nn.Tanh(),nn.Linear(16,7)),
          nn.Sequential(nn.Conv2d(4,7,3),nn.AdaptiveAvgPool2d(1),nn.Flatten())]
for net,shape in zip(models,[(12,16),(12,4,8,8)],strict=True):
    opt = SymmetryMetric(net.parameters(),span=2)
    for t in range(3):
        for _ in range(6):
            opt.zero_grad()
            nn.functional.cross_entropy(net(torch.randn(*shape)),torch.randint(7,(12,))).backward()
            opt.step()
        ref = copy.deepcopy(net)
        alt = SymmetryMetric(ref.parameters())
        alt.load_state_dict(copy.deepcopy(opt.state_dict()))
        x = torch.randn(*shape)
        for model,op in [(net,opt),(ref,alt)]:
            op.zero_grad()
            nn.functional.cross_entropy(model(x),torch.arange(12)%7).backward()
            op.step()
        assert all(torch.equal(p,q) for p,q in zip(net.parameters(),ref.parameters(),strict=True))
        stats = opt.finish_task()
        assert stats["translation"][-1][1]==7
        assert all(set(s)<={"score","left","right","previous"} for s in opt.state.values())
print("Dense-reference max error",worst,"zero-sum, softmax and state checks passed.")
