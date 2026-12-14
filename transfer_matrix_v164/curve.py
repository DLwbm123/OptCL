"""Degree 15 via two degree-seven polynomials sharing the same Gram powers."""
import torch
from matrix import root, tr, sq, norm
import math


class Higher:
    def __init__(self, device, dtype):
        k=torch.arange(16,device=device,dtype=dtype)
        a=(k+.5)*math.pi/16
        self.nodes=((1-torch.cos(a))*.5).unsqueeze(0)
        self.map=torch.cos(a[:,None]*k[None,:])/8
        self.map[:,0]*=.5
        self.ids={}

    def __call__(self,g,lr):
        m=g.size(-2)
        if m not in self.ids:
            self.ids[m]=torch.eye(m,dtype=g.dtype,device=g.device)
        eye=self.ids[m]
        scale=m/sq(g).clamp_min(1e-24)
        s=(g@tr(g))*scale
        s2=s@s
        bound=torch.minimum(s.abs().sum(-1).amax(-1)[...,None,None],
                            norm(s2).sqrt()).clamp_min(1e-12)*(1+2e-6)
        c=(root(bound*self.nodes)@self.map).split(1,dim=-1)
        j=eye-2*(s/bound)
        j2=eye-8*(s/bound)+8*(s2/bound.square())
        j3=2*(j2@j)-j
        j4=2*(j2@j2)-eye
        j8=2*(j4@j4)-eye
        def small(d):
            z=d[0]*eye+(d[1]-d[7])*j+(d[2]-d[6])*j2+(d[3]-d[5])*j3+d[4]*j4
            return z+2*(j4@(d[5]*j+d[6]*j2+d[7]*j3))
        lo=small([c[0]]+[c[i]-c[16-i] for i in range(1,8)])
        hi=small([.5*c[8]]+list(c[9:]))
        p=lo+2*(j8@hi)
        return -lr*(.5*(p+tr(p))@g),scale/(lr*lr),bound
