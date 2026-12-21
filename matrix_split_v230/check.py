"""Compare the low-rank solve to a dense linear system and restart real modules."""
import copy
import torch
from torch import nn
from optimizer import SplitMetric, sketch, solve, factors, descent, structure

torch.manual_seed(4777)
torch.set_num_threads(1)
worst = 0.
# A persistent and a one-sided direction with different strengths.
# Truncating before testing can erase both when the outlier is stronger.
stable = torch.zeros((8,8),dtype=torch.double)
stable[0,0] = 1.
impulse = torch.zeros_like(stable)
impulse[1,1] = 3.
for k in (1,2):
    f,b,_ = sketch(stable+impulse,impulse,k)
    expected = (stable/19.) if k==2 else torch.zeros_like(stable)
    for a in (f,b):
        torch.testing.assert_close((a@a.T).double(),expected,rtol=1.e-6,atol=1.e-10)
for m,n in ((25,9),(8,24),(1,19),(17,1),(10,10)):
    for level in (0.,.3,3.):
        w = torch.randn(m,n,dtype=torch.float64)
        r = level*torch.randn_like(w)
        a,b,_ = sketch(w,r,4)
        coeffs = factors(a,b,128.,w)
        l,t = 128.*(a.double()@a.double().T), 128.*(b.double()@b.double().T)
        h = torch.eye(m*n,dtype=w.dtype)+torch.kron(l,torch.eye(n))+torch.kron(torch.eye(m),t)
        p,g = torch.randn_like(w), torch.randn_like(w)
        u = torch.linalg.solve(h,p.flatten()).view_as(w)
        v = torch.linalg.solve(h,g.flatten()).view_as(w)
        expected = u - v*((g*u).sum().clamp_min(0.)/(g*v).sum())
        out,_ = descent(p,g,coeffs)
        worst = max(worst,float((out-expected).norm()/p.norm()))
        assert (out*g).sum() < 1.e-10
        torch.testing.assert_close(out,expected,atol=3.e-6,rtol=3.e-6)
        new = sketch(w,w,4)
        assert max(new[0].norm(),new[1].norm()) < 1.e-6
        aa,bb,_ = sketch(w,torch.zeros_like(w),4)
        assert aa.norm() > 0 and bb.norm() > 0
        assert not structure(torch.zeros_like(w))
        torch.testing.assert_close(structure(w),structure(w*19))
        torch.testing.assert_close(structure(w.T),structure(w))
        assert not solve(torch.zeros_like(w),coeffs).count_nonzero()

for net,shape in [(nn.Sequential(nn.Linear(17,8),nn.Tanh(),nn.Linear(8,3)),(12,17)),
                  (nn.Sequential(nn.Conv2d(2,8,3),nn.BatchNorm2d(8),nn.Conv2d(8,3,1)),(5,2,8,8)),
                  (nn.TransformerEncoderLayer(16,2,32,dropout=0,batch_first=True),(4,7,16))]:
    opt = SplitMetric(net.parameters(),span=2)
    for t in range(3):
        for _ in range(7):
            opt.zero_grad()
            net(torch.randn(*shape)).square().mean().backward()
            opt.step()
        ref = copy.deepcopy(net)
        fresh = SplitMetric(ref.parameters())
        fresh.load_state_dict(copy.deepcopy(opt.state_dict()))
        x = torch.randn(*shape)
        for model,o in ((net,opt),(ref,fresh)):
            o.zero_grad()
            model(x).square().mean().backward()
            o.step()
        for p,q in zip(net.parameters(),ref.parameters(),strict=True):
            torch.testing.assert_close(p,q,rtol=0.,atol=0.)
        data = opt.finish_task()
        assert data["steps"]==data["min_steps"]==8
        assert all(set(s) <= {"score","left","right","previous"} for s in opt.state.values())
        assert data["totals"]["history"]==(0 if not t else data["blocks"]*8)
print("Dense reference relative error",worst,"and CPU restart checks passed.")
