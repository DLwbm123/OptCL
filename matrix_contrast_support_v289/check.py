"""Enumerate all inequality signs and solve the dense KKT systems independently."""
from itertools import product
from copy import deepcopy
import torch
from torch import nn
from optimizer import geometry,optimize,margins,adjoint,ContrastMetric,AdaptiveMetric
torch.manual_seed(560132)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


def dense(w,g,p,left,right,weight,lam,k):
    m,n=w.size()
    M=torch.eye(m*n)+weight*(torch.kron(left@left.T,torch.eye(n))+torch.kron(torch.eye(m),right@right.T))
    h=(w-w.mean(0))@right@right.T
    a=torch.linalg.solve(torch.eye(n)+weight*right@right.T,h.T).T
    v=(a*h).sum(1)
    h=h/(v.max()*m+v.sum()).sqrt().clamp_min(1.e-24)
    rows=[]
    for i in range(m):
        for j in range(m):
            if (w[i]-w[j])@h[i]>1.e-13:
                z=torch.zeros_like(w)
                z[i]=h[i]
                z[j]=-h[i]
                rows.append(z.flatten())
    H=torch.stack(rows) if rows else torch.zeros((0,m*n))
    assert torch.linalg.eigvalsh(M-H.T@H).min()>-1.e-11
    q=g.flatten()
    b=p.flatten()
    b=b-q*(q@b).clamp_min(0.)/(q@q).clamp_min(1.e-25)
    for pattern in product([False,True],repeat=len(rows)):
        active=torch.tensor(pattern,dtype=torch.bool)
        J=H[active]
        F=M+lam*(J.T@J)
        y=torch.linalg.solve(F,M@b)
        normal=torch.linalg.solve(F,q)
        x=y-normal*(q@(y-k*b)).clamp_min(0.)/(q@normal).clamp_min(1.e-25)
        t=H@x
        if (t[active]<=1.e-11).all() and (t[~active]>=-1.e-11).all():
            return x,M,b
    raise ArithmeticError("no consistent sign pattern")


total,short,peak,acts=0,0,0.,0
for m,n in ((2,4),(3,2),(3,8)):
    for i in range(40):
        w,g,d=torch.randn(3,m,n)
        l,r=torch.randn(m,2),torch.randn(n,2)
        if i%11==1:
            r.zero_()
        if i%6==2:
            g.zero_()
        if i%9==3:
            l[:,0]=l[:,1]
        gamma=(0.,1.,128.)[i%3]
        keep=(0.,.8,1.,.5)[i%4]
        ref,M,p=dense(w,g,d,l,r,gamma,4.,keep)
        info=geometry(w,l,r,gamma)
        inv,v,mask,*_=info
        u,t=torch.randn_like(v),torch.randn(m,m)
        assert abs((margins(u,v,mask)*t).sum()-(u*adjoint(t,v,mask)).sum())<1.e-10
        x,checks=optimize(w,g,d,info,4.,keep,26,.001)
        assert checks[1] and max(checks[-2:])<.001
        diff=(w+x-w).flatten()-ref
        err=float(((diff@M@diff)/(p@M@p)).sqrt())
        assert err<=checks[10]+2.e-10
        peak=max(peak,err)
        total+=1
        acts+=int(checks[2])
        y,brief=optimize(w,g,d,info,4.,keep,0,1.e-7)
        if not brief[1]:
            assert torch.equal(y,d)
            short+=1
print("dense enumerations",total,"max relative difference",peak,"active",acts,"fallback",short)
assert acts>30 and short>30

for dtype in (torch.float32,torch.float64):
    torch.set_default_dtype(dtype)
    for strength in (0.,4.):
        a=nn.Linear(13,5)
        b,c=deepcopy(a),deepcopy(a)
        op=ContrastMetric(a.parameters(),stiffness=strength)
        other=ContrastMetric(b.parameters(),stiffness=strength)
        base=AdaptiveMetric(c.parameters())
        for j in range(3):
            for t in range(24):
                x,y=torch.randn(13,13),torch.randint(5,(13,))
                for model,opt in ((a,op),(b,other),(c,base)):
                    opt.zero_grad()
                    nn.functional.cross_entropy(model(x),y).backward()
                    opt.step()
                assert all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters()))
                if j==0 or strength==0.:
                    assert all(torch.equal(p,q) for p,q in zip(a.parameters(),c.parameters()))
                if t==7:
                    other=ContrastMetric(b.parameters())
                    other.load_state_dict(deepcopy(op.state_dict()))
            row=op.finish_task()
            other.finish_task()
            base.finish_task()
            assert len(row["pairs"])==int(j>0 and strength>0)
            for state in op.state.values():
                assert "geometry" not in state
            other.load_state_dict(deepcopy(op.state_dict()))
print("two dtypes, 288 steps, 12 in-task and 12 boundary reloads OK")
