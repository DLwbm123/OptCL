"""Support functions on a product of small left and right orthogonal groups."""
import math
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import minimize


def blocks(x,b):
    return F.pad(x,(0,0,0,(-len(x))%b)).reshape(-1,b,x.size(1))


def skew(x):
    return .5*(x-x.transpose(-2,-1))


def screw(g,d,b):
    a=blocks(g,b)
    c=blocks(d,b)
    return -skew(torch.bmm(a,c.transpose(1,2)))


def retract(k,deg):
    # ||K||_F <= 1 and K skew imply ||K||_op <= 1/sqrt(2).
    half=math.tan(math.radians(deg)*.5)*math.sqrt(2.)*k
    eye=torch.eye(k.size(-1),dtype=k.dtype,device=k.device)
    return torch.linalg.solve(eye-half,eye+half)


def rotate(m,r):
    blocks_out=torch.bmm(r,blocks(m,r.size(-1)))
    return blocks_out.reshape(-1,m.size(1))[:len(m)]


def common(terms):
    """Maximize the minimum normalized gain. Report a primal and a dual value."""
    names=list(terms)
    x=torch.stack([terms[k] for k in names])
    cap=x.flatten(2).norm(dim=2).sum(1)
    flat=cap<=1.e-30
    x=x/cap.clamp_min(1.e-30)[:,None,None,None]
    n=len(names)
    data=x.flatten(2).transpose(0,1)
    gram=torch.bmm(data,data.transpose(1,2)).cpu().numpy()
    def dual(weights):
        h=np.einsum("bij,j->bi",gram,weights)
        norm=np.sqrt(np.maximum(0.,h@weights)+1.e-32)
        return norm.sum(),(h/norm[:,None]).sum(0)
    mix=np.full(n,1/n)
    success=True
    if n>1 and not flat.any():
        opt=minimize(dual,mix,jac=True,method="SLSQP",bounds=[(0.,1.)]*n,
            constraints=dict(type="eq",fun=lambda w:w.sum()-1.,jac=lambda w:np.ones(n)),
            options=dict(ftol=1.e-12,maxiter=128))
        if np.isfinite(opt.x).all() and np.maximum(opt.x,0.).sum()>0:
            mix=np.maximum(opt.x,0.)
            mix=mix/mix.sum()
        success=bool(opt.success)
    if flat.any():
        mix=flat.double().cpu().numpy()
        mix/=mix.sum()
    u=(x*torch.as_tensor(mix,device=x.device)[:,None,None,None]).sum(0)
    norms=u.flatten(1).norm(dim=1)
    bound=float(norms.sum())
    k=u/norms.clamp_min(1.e-25)[:,None,None]
    gains=(x*k).flatten(1).sum(1)
    if float(gains.min())<=0.:
        k.zero_()
        gains.zero_()
    lower=float(gains.min())
    assert lower<=bound+1.e-8 and torch.isfinite(k).all()
    return k,dict(upper=bound,lower=lower,gap=bound-lower,solver_success=success,
                  weight=dict(zip(names,mix.tolist())),derivative=dict(zip(names,gains.tolist())),
                  scale=dict(zip(names,cap.tolist())))


class Orbit:
    def __init__(self,params,drift,b):
        self.shapes=[(len(p),p.numel()//len(p)) for p in params]
        self.lengths=[p.numel() for p in params]
        self.d=[v.reshape(shape).double() for v,shape in zip(drift.split(self.lengths),self.shapes)]
        self.b=b
        self.counts=[(n+b-1)//b for shape in self.shapes for n in shape]

    def pullback(self,g):
        terms=[]
        for v,m in zip(g.split(self.lengths),self.d):
            h=v.view_as(m).double()
            terms.extend([screw(h,m,self.b),screw(h.T,m.T,self.b)])
        return torch.cat(terms)

    def change(self,k,deg):
        rotations=retract(k,deg)
        eye=torch.eye(self.b,device=k.device,dtype=k.dtype)
        orth=float((torch.bmm(rotations.transpose(1,2),rotations)-eye).abs().max())
        assert orth<2.e-10
        pairs=iter(rotations.split(self.counts))
        changes=[]
        for m in self.d:
            left,right=next(pairs),next(pairs)
            updated=rotate(rotate(m,left).T,right).T
            changes.append((updated-m).reshape(-1))
        return torch.cat(changes),orth
