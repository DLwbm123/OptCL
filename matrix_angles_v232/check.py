"""Closed-form KKT conditions, inactive rows and state reloading."""
import copy
import torch
from torch import nn
from optimizer import AngleMetric,tangent_step,radii,retract,subspace

torch.manual_seed(8272)
torch.set_num_threads(1)
peak = 0.
for m,n in [(20,45),(1,12),(53,6),(13,1)]:
    for ell in [.05,2.,30.]:
        w = torch.randn(m,n,dtype=torch.double)
        w[0].zero_()
        s = torch.randn(n,min(5,n),dtype=w.dtype)
        v,_ = torch.linalg.qr(s)
        mu = 20.*torch.rand(v.size(1),dtype=w.dtype)
        coeff = (v,-mu/(1.+mu))
        b = torch.eye(n,dtype=w.dtype)+(v*mu)@v.T
        p = torch.randn_like(w)
        r,mask = radii(w)
        cap = torch.full_like(r,ell)
        d,length,size = tangent_step(p,w,coeff,cap,mask)
        y = torch.linalg.solve(b,p.T).T
        z = torch.linalg.solve(b,w.T).T
        unconstrained = y-z*torch.where(mask,(y*w).sum(1,True)/(z*w).sum(1,True).clamp_min(1.e-30),0.)
        mass = ((unconstrained@b)*unconstrained).sum(1,True).sqrt()
        ref = unconstrained*(ell/mass).clamp(max=1.)
        peak = max(peak,float((d-ref).abs().max()))
        torch.testing.assert_close(ref,d)
        assert (d*w).sum(1,True)[mask].abs().max().item()<1.e-9 if mask.any() else True
        assert (((d@b)*d).sum(1,True).sqrt() <= ell+1.e-9).all()
        value = retract(w,r*.02*d,r,mask)
        assert ((value.norm(dim=1,keepdim=True)-r)[mask]).abs().sum()<1.e-10
        assert (value[0]!=0).any()

for model,shape in [(nn.Sequential(nn.Linear(9,16),nn.ReLU(),nn.Linear(16,3)),(13,9)),
                    (nn.Conv2d(3,10,3),(7,3,9,9)),
                    (nn.TransformerEncoderLayer(16,2,32,dropout=0,batch_first=True),(4,5,16))]:
    opt = AngleMetric(model.parameters(),span=2)
    for t in range(3):
        for _ in range(7):
            opt.zero_grad()
            y = model(torch.randn(*shape))
            y.square().mean().backward()
            opt.step()
        net = copy.deepcopy(model)
        alt = AngleMetric(net.parameters())
        alt.load_state_dict(copy.deepcopy(opt.state_dict()))
        x = torch.randn(*shape)
        for a,b in [(model,opt),(net,alt)]:
            b.zero_grad()
            a(x).square().mean().backward()
            b.step()
        for p,q in zip(model.parameters(),net.parameters(),strict=True):
            torch.testing.assert_close(p,q,rtol=0.,atol=0.)
        out = opt.finish_task()
        assert out["steps"]==out["min_steps"]==8
        assert out["totals"]["radius_error_sum"]/out["totals"]["count"] < 1.e-6
        assert all(set(s)<={"score","left","right","previous"} for s in opt.state.values())
print("Max dense-reference error",peak,"and CPU restart checks passed.")
