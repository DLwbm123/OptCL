"""Check equivariance, geometric reduction and the lifetime of marginal statistics."""
import torch
from torch import nn
from optimizer import equilibrate,soften,BalancedMetric

torch.set_num_threads(1)
torch.manual_seed(518)
cfg=dict(decay=.98,damping=.1,power=.25,iterations=4)
r = torch.ones(16,1,dtype=torch.double)
c = torch.ones(1,40,dtype=torch.double)
a,b = torch.randperm(16),torch.randperm(40)
for _ in range(25):
    g,h = torch.randn(2,16,40,dtype=r.dtype)
    g[0,:]*=100.
    u,l,v = equilibrate(g[a][:,b],h[a][:,b],r[a].clone(),c[:,b].clone(),cfg)
    t,_,_ = equilibrate(g.T,h.T,c.T.clone(),r.T.clone(),cfg)
    z,_,_ = equilibrate(g,h,r,c,cfg)
    torch.testing.assert_close(z[a][:,b],u)
    torch.testing.assert_close(t,z.T)
    assert abs(float(r.mean())-1.)<1.e-12 and abs(float(c.mean())-1.)<1.e-12
    base,_,_ = equilibrate(g,h,r.clone(),c.clone(),dict(cfg,power=0))
    torch.testing.assert_close(base,soften(h,4))
assert l.min()<.75
assert not equilibrate(0.*g,0.*h,r,c,cfg)[0].count_nonzero()
net = nn.Sequential(nn.Conv2d(3,12,3),nn.Tanh(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(12,6))
opt = BalancedMetric(net.parameters(),span=3)
for _ in range(3):
    for j in range(12):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(torch.randn(8,3,11,11)),torch.arange(8)%6).backward()
        opt.step()
    assert len(opt.finish_task()["margins"])==2
    assert all(set(s)<={"score","previous","left","right"} for s in opt.state.values())
print("Marginals, transpose, permutation, isotropic reduction, zero signal and state passed.")
