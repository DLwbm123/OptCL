"""Compare to a dense active-set solve and test continuation of optimizer-only state."""
import torch
from copy import deepcopy
from optimizer import CreditMetric,importance,change,AdaptiveMetric
from matrix_split_v230.optimizer import factors,descent

torch.set_num_threads(1)
torch.manual_seed(7618)
torch.set_default_dtype(torch.float64)
errs=[]
for m,n in ((1,8),(3,6),(8,2),(5,5)):
    for j in range(32):
        a=torch.linalg.qr(torch.randn(m,min(2,m)))[0]
        b=torch.linalg.qr(torch.randn(n,min(2,n)))[0]
        a*=torch.rand(a.size(1))
        b*=torch.rand(b.size(1))
        prop,g,f=torch.randn(3,m,n)
        if j%8==0:
            g.zero_()
        coeffs=factors(a,b,128.,g)
        d,_=descent(prop,g,coeffs)
        x,dual=change(d,g,f,coeffs,.8)
        H=torch.eye(m*n)+128.*(torch.kron(a@a.T,torch.eye(n))+torch.kron(torch.eye(m),b@b.T))
        G=g.flatten()
        rhs=torch.cat([-f.flatten(),((-.2*G@d.flatten()).clamp_min(0.)).view(1)])
        z=torch.linalg.solve(H,rhs[:-1])
        if G@z>rhs[-1]:
            M=torch.zeros(m*n+1,m*n+1)
            M[:-1,:-1]=H
            M[-1,:-1]=G
            M[:-1,-1]=G
            z=torch.linalg.solve(M,rhs)[:-1]
        errs.extend([float((x-d-z.reshape_as(x)).norm()),float(((g*x).sum()-.8*(g*d).sum()).clamp_min(0.)),
                     float(((x-d).norm()-f.norm()).clamp_min(0.))])
assert max(errs)<1.e-10
t=torch.randn(7,11)
v=torch.randn_like(t)
u=torch.randn_like(t)
assert not importance(t,t,u,v,.2).any()
assert not importance(t,-t,u,v,-.3).any()
assert not importance(t,t,u,v,1.).any()
assert torch.allclose(importance(t,.2*t,u,v,.2),importance(t,t*0,u,v,0.))
assert torch.allclose(importance(t,.1*v,u,v),importance(t*7,.7*v,3*u,3*v))
print("Dense KKT, budget and importance invariances",max(errs))
for dtype in (torch.float32,torch.float64):
    for rate in (0.,1.):
        x=[torch.nn.Parameter(torch.randn(9,28,dtype=dtype)),torch.nn.Parameter(torch.zeros(9,dtype=dtype)),
           torch.nn.Parameter(torch.randn(6,5,3,3,dtype=dtype))]
        y=deepcopy(x)
        op=CreditMetric(x,span=8,restore=rate)
        ref=AdaptiveMetric(y,span=8)
        for j in range(3):
            for t in range(45):
                for p,q in zip(x,y,strict=True):
                    p.grad=q.grad=torch.randn_like(p)
                op.step()
                ref.step()
                if j==0 or rate==0.:
                    assert all(torch.equal(p,q) for p,q in zip(x,y,strict=True))
                if t==21:
                    loc=deepcopy(x)
                    twin=CreditMetric(loc)
                    twin.load_state_dict(deepcopy(op.state_dict()))
                if t>21:
                    for p,q in zip(x,loc,strict=True):
                        q.grad=p.grad
                    twin.step()
                    assert all(torch.equal(p,q) for p,q in zip(x,loc,strict=True))
            a=op.finish_task()
            b=ref.finish_task()
            assert a==twin.finish_task()
            assert a["history_bytes"]==b["history_bytes"]+a["credit_bytes"]
            assert all("work" not in state for state in op.state.values())
            if rate and j:
                assert not torch.equal(x[0],y[0])
                assert all(z[5]==45 and max(z[-3:])<.001 for z in a["credits"])
            op=CreditMetric(x)
            op.load_state_dict(deepcopy(twin.state_dict()))
print("540 steps, repeated boundary and interior reloads, full off-path reduction")
