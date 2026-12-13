import json
import torch
from pathlib import Path
from components import group_ce, candidates, flat

device = "cuda" if torch.cuda.is_available() else "cpu"
cfg = json.loads(Path("lock.json").read_text())
torch.manual_seed(4791)
for expanded in (True,False):
    z = torch.randn(8,37,device=device,dtype=torch.float64, requires_grad=True)
    ids = torch.arange(12, device=device) if expanded else torch.randperm(37,device=device)[:12]
    other = torch.arange(37,device=device)
    other = other[~torch.isin(other, ids)]
    q = torch.randn(8,12 if expanded else 37,device=device,dtype=z.dtype).softmax(1)
    mass = group_ce(z,q,ids)
    if expanded:
        q = torch.nn.functional.pad(q,(0,25))
    whole = -(q * z.log_softmax(1)).sum(1).mean()
    inside = -sum((q[:,ix]*z[:,ix].log_softmax(1)).sum(1).mean() for ix in (ids,other))
    torch.testing.assert_close(whole,mass+inside,atol=1.e-12,rtol=1.e-12)
    grad, = torch.autograd.grad(whole-mass-inside,z)
    assert float(grad.abs().max()) < 1.e-12

params = [torch.randn(45,27,device=device), torch.randn(25,6,3,3,device=device)]
w = flat(params)
def vec():
    return torch.randn_like(w)

for index in (11,12):
    anchor = w-.05*vec()
    pairs, info = candidates(params,w,anchor,vec()*.001, torch.rand_like(w)*.05+.2,
                             vec(),vec(),vec(),index,cfg,828)
    sizes = [p.numel() for p in params]
    for arm, (pos,neg) in pairs.items():
        if arm == "step":
            continue
        for candidate in (pos,neg):
            for u,v,p in zip((w-anchor).split(sizes), (candidate-anchor).split(sizes), params):
                def spectrum(x):
                    return torch.linalg.svdvals(x.reshape(len(p),-1).cpu().double())
                assert float((spectrum(u)-spectrum(v)).abs().max()) < 2.e-6
    for group in (("step","matched"), ("full","mass","shape","random")):
        vals = [float((p-w).double().norm()) for a in group for p in pairs[a]]
        assert max(vals)/min(vals) < 1.001
print("passed", device, "group decomposition, matched lengths and displacements")
