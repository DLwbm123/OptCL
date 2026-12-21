"""Independent first-order residual, feasibility, equivariance and zero tests."""
import torch
from torch import nn
from optimizer import root,one_sided,paired,PairedMetric
from matrix_split_v230.optimizer import factors,subspace

torch.manual_seed(1667)
torch.set_num_threads(1)
tol = []
activated = 0
for m,n in [(5,13),(14,4),(8,8),(1,9)]:
    k = min(m,n,4)
    for i in range(60):
        u = torch.linalg.qr(torch.randn(m,k,dtype=torch.double))[0]
        v = torch.linalg.qr(torch.randn(n,k,dtype=torch.double))[0]
        r = torch.rand(k,dtype=torch.double)
        g,x = torch.randn(2,m,n,dtype=torch.double)
        if not i:
            g.zero_()
        coeff = factors(u*r,v*r,128.,x)
        step,cost,extra,dual = one_sided(x,g,coeff,1.)
        activated += int(dual>0.)
        diag = (u.T@step@v).diagonal()
        a = 128.*r.square()
        grad = step-x+dual*g+(u*a)@u.T@step+step@(v*a)@v.T
        grad -= (u*(2.*a*diag.clamp_min(0.)))@v.T
        tol.append(max(float(grad.abs().max()),float((g*step).sum()),
                       abs(float((g*step).sum()*dual))))
assert max(tol)<1.e-9 and 0<activated<240
print("KKT",len(tol),activated,max(tol))
for m,n in [(4,7),(64,13),(1,8),(8,8)]:
    x,y = torch.randn(2,m,n)
    a,b,_,_,_ = paired(x,y,8)
    l,r,_,_,_ = paired(-x,y,8,(a,b))
    assert float(l.norm()+r.norm())<1.e-5
    l,r,_,_,_ = paired(x,y,8,(a,b))
    assert l.norm()<=a.norm()*2**.5+1.e-5
    l1,r1,_,_,_ = paired(x.T,y.T,8,(b,a))
    torch.testing.assert_close(l@subspace(r).T,subspace(r1)@l1.T,atol=1.e-5,rtol=1.e-4)
net = nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,3))
op = PairedMetric(net.parameters(),span=3)
for t in range(3):
    for _ in range(7):
        op.zero_grad()
        net(torch.randn(12,16)).square().mean().backward()
        op.step()
    q = op.finish_task()
    assert all(z[2]<1.e-4 for z in q["signed"])
print("Cancellation, bounded mass, transpose, multi-stage checks passed.")
