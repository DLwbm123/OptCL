import torch
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize
from solve import prepare,tensorize,solve_all,certificate
from torch.nn import functional as F

torch.set_num_threads(1)
rng=np.random.default_rng(78130)
torch.manual_seed(6271)
problems=[]
for j in range(112):
    d=7+j%5
    old=rng.normal(size=(d,j%7))
    x=rng.normal(size=(d,5))
    if j%4==0 and old.shape[1]:
        old[:,-1]=old[:,0]
    if j%5==0:
        x[:,0]=x[:,1]
    if j%9==0:
        x=rng.normal(size=(d,1))@rng.normal(size=(1,5))
    if j==1:
        x=old@rng.normal(size=(1,5))
    if j==2:
        old=np.eye(d)
    if j==3:
        x[:,1:]=x[:,:1]
    parts=tensorize(prepare(old,x),"cpu")
    delta=torch.randn(3,d,dtype=torch.double)
    rate=float(rng.uniform(.02,.98)) if j>5 else [0.,.5,.6,.2,1.,.5][j]
    problems.append((delta,rate,parts))

errors=[]
prec=[]
for (d,a,parts),solution in zip(problems,solve_all(problems)):
    p,q,s,vh,r,b,rho=parts
    if solution is None:
        assert a in (0.,1.) or rho<=1.e-26 or len(s)==0 or p.shape[1]==len(p)
        continue
    x,lam=solution
    diag=certificate(d,a,parts,x,lam)
    before,after,exact,gap,old,ref,movement,change,free=diag
    prec.append(float(gap/(before+1.e-10)))
    assert free>=-1.e-8 and after<=before+1.e-8
    assert old<1.e-15 and abs(float(free)*lam)<1.e-7
    # Independent optimization in the nullspace of old inputs.
    u=null_space(p.T.numpy()) if p.shape[1] else np.eye(len(p))
    v=d.numpy()
    locked=a*(v@p.numpy())@p.T.numpy()
    z0=(a*v@u).ravel()
    cap=np.dot(z0,z0)
    h=b.numpy()@b.numpy().T+rho*np.eye(len(b))
    def loss(z):
        delta=z.reshape(3,-1)@u.T+locked-v
        return .5*(delta*(delta@h)).sum()
    def jac(z):
        delta=z.reshape(3,-1)@u.T+locked-v
        return (delta@h@u).ravel()
    result=minimize(loss,z0,jac=jac,method="SLSQP",
                    constraints={"type":"ineq","fun":lambda z:cap-z@z,"jac":lambda z:-2.*z},
                    options={"ftol":1.e-11,"maxiter":500})
    assert result.success or abs(result.x@result.x-cap)<1.e-7
    errors.append(abs(result.fun-loss((x.numpy()@u).ravel()))/(1.+result.fun))

from axes import moments
for k,pad,stride in ((1,0,1),(1,0,2),(3,1,1),(3,1,2),(7,3,2)):
    layer=torch.nn.Conv2d(5,8,k,stride,pad,bias=False).double()
    group=torch.arange(30)%10
    labels=F.one_hot(group,10).T.double()/3
    x=torch.randn(30,5,17,17,dtype=torch.double)
    ref=labels@layer(x).mean((2,3))
    y=layer.weight.flatten(1)@moments(layer,x,labels)
    torch.testing.assert_close(y.T,ref)
print(len(errors),"independent constrained problems; worst relative objective and identity errors",
      max(errors),max(prec),"5 convolution identities")
assert max(errors)<1.e-6 and max(prec)<1.e-6
