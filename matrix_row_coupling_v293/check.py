"""Direct constrained minimization against the gap and optimizer lifecycle."""
from copy import deepcopy
import math
import torch
import numpy as np
from scipy.optimize import minimize,root
from optimizer import CoupledRows,coupled,RowDual
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(89371)


def oracle(z,mix):
    m,n=z.size()
    v=z.numpy()
    scale=np.linalg.norm(v)/math.sqrt(m)
    v=v/scale
    C=np.eye(m)-np.ones((m,m))/m
    rank=min(m-1,n)
    def value(x):
        y=x.reshape(m,n)
        q=y@y.T-m/rank*C
        f=.25*np.sum(y*y)-np.sum(v*y)+mix*rank/(8*m)*np.sum(q*q)
        g=.5*y-v+mix*rank/(2*m)*(q@y)
        return f/m,g.ravel()/m
    def balls(x):
        return 1.-np.sum(x.reshape(m,n)**2,axis=1)
    def jac(x):
        return (-2.*np.eye(m)[:,:,None]*x.reshape(1,m,n)).reshape(m,-1)
    A=np.tile(np.eye(n),(1,m))
    c=[dict(type="eq",fun=lambda x:A@x,jac=lambda x:A),dict(type="ineq",fun=balls,jac=jac)]
    res=minimize(value,np.zeros(m*n),method="SLSQP",jac=True,constraints=c,
                 options=dict(ftol=1.e-11,maxiter=500))
    assert res.success,(m,n,res.message,balls(res.x).min(),res.nit)
    assert balls(res.x).min()>-1.e-8 and np.linalg.norm(A@res.x)<1.e-9
    # SLSQP's objective stopping rule alone need not resolve a small distance.
    # Refine the full KKT system, explicitly checking feasibility and dual signs.
    h=res.x.reshape(m,n)
    coeff=np.vstack([A,(np.eye(m)[:,:,None]*h[None,:,:]).reshape(m,-1)])
    multipliers=np.linalg.lstsq(coeff.T,-m*value(res.x)[1],rcond=None)[0]
    def stationarity(theta):
        y=theta[:m*n]
        b=theta[m*n:m*n+n]
        s=theta[m*n+n:]
        normal=(s[:,None]*y.reshape(m,n)+b).ravel()
        return np.r_[m*value(y)[1]+normal,A@y,np.minimum(s,balls(y))]
    f=root(stationarity,np.r_[res.x,multipliers],tol=1.e-11)
    assert np.linalg.norm(stationarity(f.x))<1.e-8
    return scale*torch.tensor(f.x[:m*n].reshape(m,n))


worst=0.
for mix in (0.,.5):
    accepted,refused=0,0
    for m,n in ((3,6),(5,2),(7,7),(10,4)):
        for t in range(12):
            z=torch.randn(m,n)
            z[0]*=(1.,4.,20.)[t%3]
            z=z-z.mean(0)
            exact=oracle(z,mix)
            y,d=coupled(z,mix,48,.005)
            if d[1]:
                accepted+=1
                err=float((y-exact).norm()/z.norm())
                assert err<d[6]+2.e-6,(err,d[6])
                assert d[8:].max()<1.e-10
                worst=max(worst,err)
            else:
                assert torch.equal(y,z)
            y,short=coupled(z,mix,0,.005)
            if not short[1]:
                assert torch.equal(y,z)
                refused+=1
    print("SLSQP",mix,"of 48 accepted",accepted,"max difference",worst,"0-iteration fallback",refused)
    assert accepted>=34 and refused>=35
for m,n in ((10,512),(10,192),(7,512),(40,8)):
    count,large=0,0.
    for i in range(24):
        z=torch.randn(m,n,dtype=torch.float32)
        z[:i%4]*=(i%6+1)
        z-=z.mean(0)
        y,d=coupled(z,.5,48,.005)
        count+=int(d[1])
        large=max(large,float(d[6]))
    print(m,n,"of 24 accepted",count,"largest used bound",large)
assert not coupled(z*0,.5,48,.005)[0].any()
for cond in (True,False):
    net=torch.nn.Linear(12,5)
    copy=deepcopy(net)
    base=deepcopy(net)
    op=CoupledRows(net.parameters(),condition=cond)
    other=CoupledRows(copy.parameters(),condition=cond)
    older=RowDual(base.parameters(),condition=cond)
    for j in range(2):
        for t in range(27):
            x,y=torch.randn(9,12),torch.randint(5,(9,))
            for model,opt in ((net,op),(copy,other),(base,older)):
                opt.zero_grad()
                torch.nn.functional.cross_entropy(model(x),y).backward()
                opt.step()
            assert all(torch.equal(a,b) for a,b in zip(net.parameters(),copy.parameters()))
            if cond:
                assert all(torch.equal(a,b) for a,b in zip(net.parameters(),base.parameters()))
            if t==14:
                other=CoupledRows(copy.parameters())
                other.load_state_dict(deepcopy(op.state_dict()))
        info=op.finish_task()
        other.finish_task()
        older.finish_task()
        assert len(info["row_stats"])==int(not cond and not j)
print("108 steps and four restores")
