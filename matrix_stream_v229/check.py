"""Check the geometry, task transitions, and real module interfaces on CPU."""
import copy
import math
import torch
from torch import nn
from optimizer import SpectralDrift, project, compress, limit_motion, subspace, soften

torch.set_num_threads(1)
torch.manual_seed(3174)
for m,n in [(33,12),(8,32),(1,23),(19,1),(18,18)]:
    x = torch.randn(m,n,dtype=torch.double)
    u,s,v = torch.linalg.svd(x,full_matrices=False)
    r = s/s.norm()
    for _ in range(4):
        r = 1.5*r-.5*r**3
    torch.testing.assert_close(soften(x,4), (u*(r/r.norm()))@v)
    left,right = compress(x,6)
    a,b = subspace(left).double(), subspace(right).double()
    d = torch.randn_like(x)
    q = project(d,a,b)
    torch.testing.assert_close(q,project(q,a,b),atol=1.e-6,rtol=1.e-5)
    for p in [d,-d,torch.randn_like(d)]:
        energy = p.new_tensor(.3)
        z = limit_motion(p,q,energy,12.,12.)
        resid = z-p + 12.*(z*q).sum().clamp_min(0.)*q/(q.square().sum()+12.*energy)
        torch.testing.assert_close(resid,torch.zeros_like(z))
        assert z.norm() <= p.norm()*(1+1.e-7)
    assert not soften(torch.zeros_like(x),4).count_nonzero()

for net, shape in [(nn.Sequential(nn.Linear(17,8),nn.Tanh(),nn.Linear(8,3)),(12,17)),
                   (nn.Sequential(nn.Conv2d(2,8,3),nn.BatchNorm2d(8),nn.Conv2d(8,3,1)),(5,2,8,8)),
                   (nn.TransformerEncoderLayer(16,2,32,dropout=0,batch_first=True),(4,7,16))]:
    opt = SpectralDrift(net.parameters())
    for stage in range(3):
        for _ in range(3):
            opt.zero_grad()
            net(torch.randn(*shape)).square().mean().backward()
            opt.step()
        ref = copy.deepcopy(net)
        fresh = SpectralDrift(ref.parameters())
        fresh.load_state_dict(copy.deepcopy(opt.state_dict()))
        x = torch.randn(*shape)
        for model, o in ((net,opt),(ref,fresh)):
            o.zero_grad()
            model(x).square().mean().backward()
            o.step()
        for p,q in zip(net.parameters(),ref.parameters(),strict=True):
            torch.testing.assert_close(p,q,atol=0,rtol=0)
        stats = opt.finish_task()
        assert stats["min_steps"] == stats["steps"] == 4
        assert stats["totals"]["history"] == (0 if stage==0 else stats["blocks"]*4)
        assert all(set(s) <= {"left","right","previous"} for s in opt.state.values())
print("CPU geometry, spectral response, proximal residual, MLP, convolution, transformer and restart passed.")
