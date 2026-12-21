"""Dense KKT checks for all four active sets, plus the random-walk budget identity."""
from copy import deepcopy
import torch
from optimizer import RadiusMetric,project,magnitude
from matrix_split_v230.optimizer import factors

torch.manual_seed(172)
torch.set_num_threads(1)
worst = 0.
counts = [0]*4
dtype = torch.double
for m,n in ((4,6),(3,2),(7,4),(3,1),(1,5)):
    for t in range(220):
        a,b = [torch.linalg.qr(torch.randn(d,min(d,2),dtype=dtype)).Q*torch.rand(min(d,2),dtype=dtype)
               for d in (m,n)]
        u,g,p = torch.randn(3,m,n,dtype=dtype).unbind()
        if t%17==0:g.zero_()
        if t%23==0:u.zero_()
        if t%11==0:p=-g
        if t%13==0:p=g
        coeff = factors(a,b,128.,p)
        M = lambda z:z+128.*(a@(a.T@z)+(z@b)@b.T)
        u2 = magnitude(u,a,b,128.)
        prev = u2*(1.5 if t%4==0 else 1.)
        x,rr,alpha,beta,ref,plane = project(u,p,g,coeff,u2,prev,2.)
        if alpha==0.:
            assert x.norm()<1.e-10 and u2<1.e-10
            continue
        k = int(plane)+2*int(alpha<1.-1.e-7)
        counts[k]+=1
        lam,mu = (1.-alpha)/alpha,beta/alpha
        val = (u+x).flatten().dot(M(u+x).flatten())-rr
        dot = (g*x).sum()
        grad = (M(x)-p+lam*M(u+x)+mu*g).norm()
        err = max(0.,grad.item(),val.item(),dot.item(),abs((val*lam).item()),abs((dot*mu).item()),
                  -lam.item(),-mu.item())
        worst = max(worst,err)
print("Maximum KKT error",worst,"active sets",counts)
assert worst<1.e-8 and min(counts)>40
net = torch.nn.Sequential(torch.nn.Linear(20,16),torch.nn.Tanh(),torch.nn.Linear(16,4))
op = RadiusMetric(net.parameters(),span=4,rms=.01)
for t in range(3):
    for i in range(39):
        z = torch.randn(12,20) if i%3==0 else z
        op.zero_grad()
        net(z).square().mean().backward()
        op.step()
    out = op.finish_task()
    for line in out["stage_norm"]:
        assert max(line[7:10])<.001
        assert abs(2.*line[4]-line[5])<1.e-5*(1.+line[5])
        assert t==0 or line[4]>0
    new = RadiusMetric(net.parameters())
    new.load_state_dict(deepcopy(op.state_dict()))
    op = new
print("Three stages with restoration passed.")
