"""Separate training observations and privileged evaluator data. CUDA FP64."""
from dataclasses import dataclass
import hashlib
import numpy as np
import torch

def host(x):
    return x.detach().cpu().numpy()

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:20]

def orth(x):
    return torch.linalg.qr(x,mode='reduced').Q

@dataclass
class World:
    seed: int
    index: int
    stress: str

    def generate(self):
        gen=torch.Generator(device='cuda').manual_seed(self.seed)
        def normal(*shape):
            return torch.randn(shape,device='cuda',dtype=torch.float64,generator=gen)
        def tensor(a):
            return torch.tensor(a, device='cuda',dtype=torch.float64)
        q,u,v=orth(normal(64,4)),orth(normal(48,4)),orth(normal(4,4))
        perm=torch.randperm(3,generator=gen,device='cuda')+1
        v=v[:,torch.cat((torch.zeros(1,device='cuda',dtype=torch.long),perm))]
        i=self.index
        energy=tensor([1,.01,.01,.01])
        pi=tensor([.9,.9,.1,.9 if i&4 else .1])
        hs=tensor([1,.1,.1,1 if i&2 else .1])
        ks=tensor([.1,0,0,1 if i&1 else 0])
        def rotate(angle,a,b):
            r=torch.eye(4,device='cuda',dtype=torch.float64)
            c,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
            r[a,a]=r[b,b]=c
            r[a,b],r[b,a]=-s,s
            return v@r
        kv=nv=v
        if self.stress in ('angle30','angle60','compatible'):
            kv=rotate(60 if self.stress=="angle30" else 30,0,3)
        if self.stress=='compatible_mixed':
            kv=rotate(45,0,1)
        if self.stress=='noise_axes':
            nv=rotate(45,1,3)
        if self.stress=='pure':
            pi[3]=0
        if self.stress=='near':
            hs[3]=hs[1]*(1+1e-7)
        mu=(u*(energy*pi).sqrt())@v.T
        h=(v*hs)@v.T
        k=(kv*ks)@kv.T
        if self.stress=='compatible':
            free=kv[:,ks==0]
            mu=mu@torch.linalg.solve(h,free)@torch.linalg.solve(free.T@torch.linalg.solve(h,free),free.T)
            # Ensure unconstrained minimizer lies in the historical null space.
            mu=mu@h
        if self.stress=='compatible_mixed':
            free=kv[:,ks==0]
            opt=torch.linalg.solve(h,mu.T).T@free@free.T
            opt=.8*opt/torch.linalg.norm(opt)
            mu=opt@h
            assert torch.linalg.norm(opt@k)<1e-12
            sensitive=kv[:,ks>0]
            fraction=torch.linalg.norm(mu@sensitive)/torch.linalg.norm(mu)
            assert .1<fraction<.99
        noise=(energy*(1-pi)).sqrt()
        samples=normal(2,256,4)
        coeff=samples.reshape(2,8,32,4).mean(2)*16*noise
        z=mu+(u*coeff[...,None,:])@nv.T
        hz=normal(256,4)
        hsqrt=(v*hs.sqrt())@v.T
        # Apply the sample Hessian to each of four work-space basis vectors.
        hv=lambda e: hsqrt@(hsqrt@e+hz.T@(hz@(hsqrt@e))/256)/2
        hh=torch.stack([hv(e) for e in torch.eye(4,device='cuda',dtype=torch.float64)],dim=1)
        x=normal(512,4)@(kv*ks.sqrt()).T
        kh=x.T@x/512
        # Common old least-squares fit. Keep Adam moments from the training path;
        # exact terminal LS refit puts the fork at the old population stationary point.
        w=normal(48,4)*.1
        ma=torch.zeros_like(w@q.T); va=torch.zeros_like(ma)
        mq=torch.zeros_like(w); vq=torch.zeros_like(w)
        for t in range(1,17):
            xb=x[(t-1)*32:t*32]
            g=(w@xb.T)@xb/32
            ga=g@q.T
            ma=.9*ma+.1*ga; va=.999*va+.001*ga.square()
            mq=.9*mq+.1*g; vq=.999*vq+.001*g.square()
            w-=.01*(mq/(1-.9**t))/(torch.sqrt(vq/(1-.999**t))+1e-8)
        e=torch.zeros_like(mu)
        if self.stress=='residual':
            ref=normal(48,4)*.015
            e=ref@k
            eo=ref@kh
        else:
            eo=torch.zeros_like(e)
        obs=dict(z=host(z[0]), pilot=host(z[1]),h=host(hh), k=host(2*kh),old=host(eo),
                 q=host(q),ma=host(ma),va=host(va),mq=host(mq),vq=host(vq))
        truth=dict(mu=host(mu),h=host(h),k=host(k),old=host(e),axes=host(v),
                   s=host(mu.T@mu),n=host((nv*noise.square())@nv.T))
        return obs,truth
