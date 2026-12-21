"""Compare the two-mode solver with a dense reduced trust-region eigensystem."""
from copy import deepcopy
import math
import torch
from optimizer import ResponseMetric, AdaptiveMetric, common, adjoint, solve

torch.manual_seed(81292)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


def exact(w,g,d,tau,rho):
    m,n=w.shape
    H=torch.kron(torch.eye(m)-torch.ones(m,m)/m,torch.ones(1,n)/math.sqrt(n))
    a=H@(w+d).flatten()
    radius=(w+d-(w+d).mean(0)).norm()/math.sqrt(n)
    h=a*(1.-radius/a.norm().clamp_min(1.e-30)).clamp_min(0.)
    if not d.norm() or not h.norm():
        return d
    Z=(torch.linalg.svd(g.reshape(1,-1),full_matrices=True).Vh[1:].T
       if g.norm() else torch.eye(m*n))
    T=H@Z
    eig,U=torch.linalg.eigh(tau*torch.eye(Z.size(1))+T.T@T)
    rhs=U.T@T.T@h
    def step(mu):
        return -Z@(U@(rhs/(eig+mu)))
    if step(0.).norm()<=rho*d.norm():
        return d+step(0.).view_as(d)
    L,R=0.,1.
    while step(R).norm()>rho*d.norm():
        R*=2
    for _ in range(80):
        t=(L+R)*.5
        if step(t).norm()<=rho*d.norm():
            R=t
        else:
            L=t
    return d+step(R).view_as(d)


err,fail,act,cap=0.,0,0,0
for m,n in [(3,2),(4,7),(10,4),(5,3)]:
    for j in range(36):
        x,g,d=[torch.randn(m,n) for _ in range(3)]
        if j%3:
            x=x+torch.randn(m,1)*3
        if j%4==0:
            g=adjoint(torch.randn(m),n)
        if j%6==0:
            g=torch.zeros_like(g)
        if j%7==0:
            d=d*.003
        d=d-g*(d*g).sum().clamp_min(0.)/g.square().sum().clamp_min(1.e-30)
        tau,rho=(.25,.5) if j%2 else (1.,.2)
        ref=exact(x,g,d,tau,rho)
        y,a=solve(x,g,d,tau,rho,32,.001)
        assert a[1]
        act+=int(a[2])
        cap+=int(a[3])
        e=float((y-ref).norm()/d.norm())
        err=max(e,err)
        assert e<=a[11]+1.e-10 and a[12]<1.e-10 and a[14]<=rho+1.e-10
        bad,b=solve(x,g,d,tau,rho,0,.001)
        if not b[1]:
            assert torch.equal(bad,d)
            fail+=1
        z,_=solve(x,g,d*0.,tau,rho,32,.001)
        assert not z.norm()
assert err<1.e-6 and min(act,cap,fail)>0
print("144 dense cases",err,act,cap,fail)

for dtype in (torch.float32,torch.float64):
    for fraction in (0.,.5):
        net=torch.nn.Linear(13,6).to(dtype)
        other=deepcopy(net)
        op=ResponseMetric(net.parameters(),radius_fraction=fraction,condition=True,coefficient=.5)
        base=AdaptiveMetric(other.parameters(),condition=True,coefficient=.5)
        for t in range(3):
            for i in range(22):
                x=torch.randn(18,13,dtype=dtype)
                y=torch.randint(6,(18,))
                for m,active in ((net,op),(other,base)):
                    active.zero_grad()
                    torch.nn.functional.cross_entropy(m(x),y).backward()
                    active.step()
                if not fraction or not t:
                    assert torch.equal(net.weight,other.weight)
                if i==9:
                    temp=ResponseMetric(net.parameters())
                    temp.load_state_dict(deepcopy(op.state_dict()))
                    op=temp
            data=op.finish_task()
            base.finish_task()
            if fraction and t:
                r,=data["response_control"]
                assert r[3]==r[4]==22
print("264 updates, 12 restores, disabled and initial parity.")
