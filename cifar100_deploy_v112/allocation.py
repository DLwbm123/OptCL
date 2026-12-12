"""A common two-risk price with the existing per-block deployment radii."""
import numpy as np
import torch


class Block:
    def __init__(self,d):
        self.r=d.norm()
        self.u=d/self.r.clamp_min(1.e-30)
        self.h=0.

    def attach(self,a,b):
        h=torch.maximum(a.norm(),b.norm())
        if float(self.r)<=1.e-12 or float(h)<=1.e-14:
            self.stack=None
            return
        self.h=float(h)
        self.stack=torch.stack((self.u,a/h,b/h))
        self.gram=(self.stack@self.stack.T).cpu().numpy()

    def evaluate(self,weight,tau):
        if not self.h:
            return np.zeros(2),0.,0.,np.array([1.,0.,0.]),1.
        e=np.array([1.,tau*weight,tau*(1.-weight)])
        t=self.gram@e
        length=float(np.sqrt(np.dot(e,t)))
        if length<.49:
            raise ValueError("support direction numerically degenerate")
        coeff=e/length
        costs=self.h*(t[1:]/length-self.gram[1:,0])
        cosine=t[0]/length
        hull=self.h*(length-t[0])/tau
        penalty=self.h*(1.-cosine)/tau
        return costs,hull,penalty,coeff,cosine

    def value(self,pair,mirror):
        coeff,cosine=pair
        if not self.h:
            return self.r*self.u
        if mirror:
            coeff=np.array([2*cosine,0.,0.])-coeff
        return self.r*(self.stack.T@self.u.new_tensor(coeff))


class Allocation:
    def __init__(self,directions,old,new):
        self.blocks=[Block(d.double()) for d in directions]
        self.norms=[]
        def normalize(rows):
            v=[-b.r*g.double() for b,g in zip(self.blocks,rows)]
            total=sum(g.norm() for g in v)
            if not torch.isfinite(total) or not total>1.e-18:
                raise ValueError("unresolved deployment gradient")
            self.norms.append(float(total))
            return [g/total for g in v]
        for b,u,v in zip(self.blocks,normalize(old),normalize(new)):
            b.attach(u,v)

    def point(self,w,tau):
        x=[b.evaluate(w,tau) for b in self.blocks]
        gains=sum(z[0] for z in x)
        bound=sum(z[1] for z in x)
        penalty=sum(z[2] for z in x)
        return gains,bound,penalty,[z[3:] for z in x]

    def solve(self,tau,mode="joint"):
        if not 0<tau<=.5:
            raise ValueError("invalid angular budget")
        def derivative(w):
            g=self.point(w,tau)[0]
            return g[0]-g[1]
        if mode=="equal":
            w=.5
        elif mode=="recent" or derivative(0.)>=0:
            w=0.
        elif derivative(1.)<=0:
            w=1.
        else:
            a,b=0.,1.
            for _ in range(48):
                w=.5*(a+b)
                if derivative(w)>0:
                    b=w
                else:
                    a=w
            w=.5*(a+b)
        gains,bound,penalty,pairs=self.point(w,tau)
        optimum=float(min(gains)-penalty)
        return pairs,dict(weight=w,tau=tau,old=float(gains[0]),current=float(gains[1]),
                          predicted_old=float(gains[0])*self.norms[0],
                          predicted_new=float(gains[1])*self.norms[1],penalty=penalty,
                          bound=bound,gap=bound-optimum,objective=optimum,
                          cosine=min(z[1] for z in pairs))

    def move(self,plan,mirror=False):
        return [b.value(p,mirror) for b,p in zip(self.blocks,plan)]
