"""Signed task displacement as a directional hypothesis for accumulated drift."""
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path("../transfer_transport_v144").resolve()))
from transport import Controller,flat,Planes,response


def scramble(mats,t,seed):
    rng=torch.Generator(device=t.device).manual_seed(seed)
    ans=[]
    for p,z in zip(mats,t.split([p.numel() for p in mats])):
        x=z.view(len(p),-1)
        def signs(n):
            return 2*torch.randint(2,(n,),device=t.device,generator=rng)-1
        ans.append(signs(x.shape[0])[:,None]*x*signs(x.shape[1])[None,:])
    return flat(ans)


def signed(geo,t,x,transpose,energy=False):
    """Negative projections, separately for every pair on the active axis."""
    out=[None]*len(geo.sizes)
    inputs=[a.split(geo.sizes) for a in (t,x)]
    losses=[]
    for shape,ids in geo.groups.items():
        def pack(parts):
            v=torch.stack([parts[i] for i in ids]).reshape(len(ids),*shape)
            return v.transpose(1,2) if transpose else v
        prior,point=map(pack,inputs)
        n=2*(prior.shape[1]//2)
        product=(prior[:,:n]*point[:,:n]).sum(-1)
        dot=product[:,::2]+product[:,1::2]
        if energy:
            q=prior[:,:n].square().sum(-1)
            norm=q[:,::2]+q[:,1::2]
            term=dot.clamp_max(0.).square()/norm.clamp_min(torch.finfo(t.dtype).tiny)
            losses.append(term.sum(dtype=torch.float64))
        else:
            h=torch.zeros_like(prior)
            h[:,:n]=-prior[:,:n]*(dot<0).repeat_interleave(2,dim=1).unsqueeze(-1)
            if transpose:
                h=h.transpose(1,2)
            for i,v in zip(ids,h.unbind()):
                out[i]=v.reshape(-1)
    return torch.stack(losses).sum() if energy else torch.cat(out)


def erosion(geo,t,x):
    z=sum(signed(geo,t,x,axis,True) for axis in (False,True))*.5
    return float((z/t.double().square().sum()).sqrt())


class Direction:
    def __init__(self,ps,opt,prior,anchor,arm,cfg,seed):
        self.name=arm
        self.anchor=anchor
        self.prior=scramble(ps,prior,seed+cfg["sign_seed_offset"]) if arm=="scrambled" else prior
        # v144 calls its external linear-score interface "teacher". Here the score
        # comes solely from T and the optimizer state. No teacher is instantiated.
        self.engine=Controller(ps,opt,"teacher",cfg["angle"],0 if arm=="instant" else cfg["horizon"])

    @torch.no_grad()
    def apply(self,before,j):
        c=self.engine
        v=flat(c.slots("exp_avg_sq"))
        m=flat(c.slots("exp_avg"))
        move=-response(v,c.group,j,c.h)[1]*m
        target=move-c.passive if self.name=="current" else before-self.anchor+move
        h=signed(c.geom,self.prior,target,j%2==0)
        c.apply(before,[h],j)
