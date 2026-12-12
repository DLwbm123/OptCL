"""Compute a minimax compromise on an entire domain proposal."""
import numpy as np
import torch
from response_optimizer.qp import box_minimum,gram


def solve(k,h,scalar=False):
    scale = max(1.e-20,np.linalg.norm(k),np.linalg.norm(h))
    k,h = k/scale,h/scale
    q,g = k[1:,0],k[1:,1:]

    def risks(a):
        return max(0.,k[0,0]+a@(g@a-2*q)),max(0.,a@h@a)

    left,right = 0.,1.
    best = np.zeros(3)
    upper,lower = max(risks(best)),0.
    for j in range(60):
        if upper-lower<1.e-9:
            break
        t = (left+right)/2
        mat = t*g+(1-t)*h
        if scalar:
            s = np.clip(t*q.sum()/max(1.e-20,mat.sum()),0,1)
            a = np.full(3,s)
        else:
            a,_ = box_minimum(t*np.diag(q),mat)
        f,o = risks(a)
        val = max(f,o)
        if val<upper:
            best,upper = a,val
        d = 2*(mat@a-t*q)
        slope = min(0.,d.sum()) if scalar else np.minimum(d,0.).sum()
        lower = max(lower,t*f+(1.-t)*o+slope-d@a)
        if f>o:
            left=t
        else:
            right=t
    assert -1.e-8<=upper-lower<1.e-7
    return best,dict(a=best.tolist(),loss=upper*scale,lower=lower*scale,gap=upper-lower,
                     base=k[0,0]*scale,risks=[v*scale for v in risks(best)])


class Allocation:
    def __init__(self,scalar=False):
        self.scalar = scalar

    def __call__(self,rows,target,x,tri,history):
        z = torch.cat((target[None],rows))
        b = torch.cholesky_solve(x.T@z,tri)
        k = gram(z,z-x@b)
        k = ((k+k.T)/2).cpu().numpy()
        h = gram(rows,rows).cpu().numpy()
        tied,control = solve(k,h,True)
        if self.scalar:
            a,info = tied,control.copy()
        else:
            a,info = solve(k,h)
        assert info["loss"]<=control["loss"]+1.e-6*max(1.,np.linalg.norm(k))
        info["tied"] = control["loss"]
        info["scalar"] = float(tied[0])
        return a,info
