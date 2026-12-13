"""Finite rotations of a single optimizer proposal. No cumulative correction."""
import math
import torch
from collections import defaultdict


class Proposal:
    def __init__(self,params,angle,variant,seed):
        self.params=params
        self.c=math.cos(math.radians(angle))
        self.s=math.sin(math.radians(angle))
        self.variant=variant
        self.rng=torch.Generator(device=params[0].device).manual_seed(seed)
        self.groups=defaultdict(list)
        for i,p in enumerate(params):
            self.groups[tuple(p.shape)].append(i)
        self.metrics=[]

    @torch.no_grad()
    def apply(self,before,proxy,index,extra=None):
        # Matrices of the same shape can be packed without mixing the planes.
        transpose=index%2==0
        protected=self.variant!="free"
        random=self.variant=="random"
        groups=[]
        stats=[]
        grad=[p.grad for p in self.params]
        for ids in self.groups.values():
            def pack(src):
                t=torch.stack([src[i] for i in ids]).reshape(len(ids),len(src[ids[0]]),-1)
                return t.transpose(1,2) if transpose else t
            current=pack(self.params)
            origin=pack(before)
            u=current-origin
            pairs=u.size(1)//2
            if not pairs:
                continue
            n=2*pairs
            v,w=u[:,:n:2],u[:,1:n:2]
            def change(grad):
                a,b=grad[:,:n:2],grad[:,1:n:2]
                even=(self.c-1)*(a*v+b*w).sum(-1)
                odd=self.s*(b*v-a*w).sum(-1)
                return even+odd,even-odd
            g=pack(grad)
            plus,minus=change(g)
            if random:
                left=torch.randint(2,plus.shape,device=plus.device,generator=self.rng).bool()
                ap,am=(~left).float(),left.float()
                ap,am=ap-0.5,am-0.5
            else:
                h=pack(proxy)
                ap,am=change(h)
            if protected:
                ap=ap.masked_fill(plus>0,torch.inf)
                am=am.masked_fill(minus>0,torch.inf)
            if extra is not None:
                full=pack(extra)
                fp,fm=change(full)
                ap=ap.masked_fill(fp>0,torch.inf)
                am=am.masked_fill(fm>0,torch.inf)
            pos=(ap<0)&(ap<=am)
            neg=(am<0)&(am<ap)
            turn=pos|neg
            s=(pos.float()-neg.float()).unsqueeze(-1)*self.s
            # Use the original FP32 value unchanged on zero-angle planes.
            corr=torch.zeros_like(u)
            corr[:,:n:2]=(self.c-1)*v-s*w
            corr[:,1:n:2]=(self.c-1)*w+s*v
            corr[:,:n]*=turn.repeat_interleave(2,dim=1).unsqueeze(-1)
            updated=current+corr
            delta=updated-current
            new=(g*delta).sum(dtype=torch.float64)
            old=new.new_zeros(()) if random else (h*delta).sum(dtype=torch.float64)
            stats.append(torch.stack((new,old,turn.sum().double(),torch.full_like(new,turn.numel()),
                  (u*u).sum(dtype=torch.float64),(delta*delta).sum(dtype=torch.float64),
                  ((delta-corr)**2).sum(dtype=torch.float64),
                  (full*delta).sum(dtype=torch.float64) if extra is not None else new.new_zeros(()))))
            groups.append((ids,current,updated))
        total=torch.stack(stats).sum(0)
        ok=torch.isfinite(total).all()
        if protected:
            ok=ok & (total[0]<=0)
        if not random:
            ok=ok & (total[1]<=0)
        if extra is not None:
            ok=ok & (total[7]<=0)
        for ids,current,updated in groups:
            values=torch.where(ok,updated,current)
            if transpose:
                values=values.transpose(1,2)
            for i,value in zip(ids,values.unbind()):
                self.params[i].copy_(value.reshape_as(self.params[i]))
        self.metrics.append(torch.cat((total,ok.double().view(1))))

    def finish(self):
        v=torch.stack(self.metrics)
        assert torch.isfinite(v).all() and (v[:,4]>0).all()
        active=v[:,-1]
        assert self.variant=="free" or (active*v[:,0]<=0).all()
        assert self.variant=="random" or (active*v[:,1]<=0).all()
        extra={}
        if self.variant=="joint":
            assert (active*v[:,7]<=0).all()
            extra=dict(worst_full=float((active*v[:,7]).max()),sum_full=float((active*v[:,7]).sum()))
        return dict(steps=len(v),rejected=int((1-active).sum()),**extra,
                    changed=int(((v[:,5]>0)&active.bool()).sum()),
                    share=float((v[:,2]*active).sum()/v[:,3].sum()),
                    relative=float(((v[:,5]/v[:,4]).sqrt()*active).mean()),
                    rounding=float((v[:,6]/v[:,4]).sqrt().max()),
                    new_change=float((active*v[:,0]).sum()),
                    worst=float((active*v[:,0]).max()),
                    proxy_change=None if self.variant=="random" else float((active*v[:,1]).sum()))
