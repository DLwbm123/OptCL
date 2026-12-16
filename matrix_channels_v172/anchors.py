"""Task-boundary compression of the signed targets and motion directions."""
import torch
from geometry import tr


def probes(w,rank,seed):
    # Recreate the same probes at exit. Do not retain a full matrix snapshot.
    generator=torch.Generator(device=w.device).manual_seed(seed)
    a=w.double()
    def apply(x):
        z=torch.randn(x.shape[0],x.shape[-1],rank,device=x.device,
                      dtype=x.dtype,generator=generator)
        return x@z
    return apply(a),apply(tr(a))


def merge(w,change,prior,randomized,generator):
    """Columns of v live on the right of w, targets are w v."""
    q,s,_=torch.linalg.svd(change.cpu().double(),full_matrices=False)
    r=s.shape[-1]
    if randomized:
        perms=torch.stack([torch.randperm(q.size(1),generator=generator) for _ in range(len(q))])
        sign=2*torch.randint(0,2,(*perms.shape,1),generator=generator)-1
        q=q.gather(1,perms[:,:,None].expand_as(q))*sign
    s=s.masked_fill(s<1e-7*s.amax(1,keepdim=True),0.)
    energy=s.square()
    weights=energy/energy.sum(1,keepdim=True).clamp_min(1e-80)
    q=q*(weights>0)[:,None,:]
    v=q.to(w)
    target=w@v
    if prior is None:
        return (v.contiguous(),target.contiguous(),weights[:,None,:].to(w).contiguous()),0.
    old,stored,values=(x.cpu().double() for x in prior)
    # The square-root factors A and Z represent H=A A^T and F=Z A^T.
    a=torch.cat((old*values.sqrt(),q*weights.sqrt()[:,None]),-1)
    z=torch.cat((stored*values.sqrt(),target.cpu().double()*weights.sqrt()[:,None]),-1)
    basis,sigma,vt=torch.linalg.svd(a,full_matrices=False)
    sigma=sigma[:,:r]
    active=sigma>1e-7*sigma.amax(1,keepdim=True)
    basis=basis[:,:,:r]*active[:,None]
    y=(z@tr(vt[:,:r,:]))/sigma[:,None,:].clamp_min(1e-80)*active[:,None]
    eig=sigma[:,None,:].square()*active[:,None]
    check_h=(a@(tr(a)@basis)-basis*eig).abs().amax()
    check_f=(z@(tr(a)@basis)-y*eig).abs().amax()
    err=torch.maximum(check_h,check_f).item()
    assert err<1e-7
    return tuple(x.to(w).contiguous() for x in (basis,y,eig)),err


def store(w,entry,prior,rank,seed,mixed):
    exit=probes(w,rank,seed)
    rng=torch.Generator().manual_seed(seed+7193)
    sides=[]
    residual=0.
    for j,(a,b) in enumerate(zip(entry,exit,strict=True)):
        block,e=merge(tr(w) if j==0 else w,b-a,None if prior is None else prior[j],mixed,rng)
        sides.append(block)
        residual=max(residual,e)
    assert all(torch.isfinite(x).all() for side in sides for x in side)
    return tuple(sides),residual


def normalize(sides):
    def scale(side):
        v,j,e=side
        return v,j,e/e.amax(-1,keepdim=True).clamp_min(1e-30)
    return tuple(scale(side) for side in sides)


class Bank:
    def __init__(self,stage,memories):
        self.tasks=stage+1
        self.memories=memories
        self.nbytes=sum(x.numel()*x.element_size() for pair in memories for side in pair for x in side)
