"""Batch identical shapes without linking parameter names to optimizer behavior."""
from collections import defaultdict
from pathlib import Path
import sys
from weakref import ref
import torch
from torch import nn

root=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(root),str(root/"matrix_gradient_profile_v203")]
from matrix_signed_metric_v209.optimizer import Rule,inner,tr,cubic
from adapter import Operator,batch


class Compare(Rule):
    @torch.no_grad()
    def __init__(self,w,mode,batches,prior=None):
        self.control=mode=="length"
        super().__init__(w,"full" if self.control else mode,batches,prior)
        self.worst=w.new_zeros(2)

    @torch.no_grad()
    def update(self,w,g,lr,base,rms):
        result,stats=super().update(w,g,lr,base,rms)
        if stats is None:
            return result,stats
        error=w.new_zeros(())
        if self.control:
            # Equalize each layer's step at this very state, not across trajectories.
            length=inner(result-w,result-w).sqrt()
            swap=g.shape[-2]>g.shape[-1]
            x=tr(g).contiguous() if swap else g
            y=self.metric(x)@x
            a=y*(length/inner(y,y).sqrt().clamp_min(1.e-20))
            result=w-(tr(a) if swap else a)
            step=lr/base*rms*w[0].numel()**.5
            error=(inner(result-w,result-w).sqrt()-length).abs().max()/step
        self.worst.copy_(torch.maximum(self.worst,torch.stack((stats[:,10].max(),error))))
        return result,stats


class Grouped(Operator):
    block=Compare

    @torch.no_grad()
    def __init__(self,params,stage,plan,mode,batches,book):
        self.model=nn.ParameterList(params)
        self.plan=plan
        self.rate=plan["rate"]
        self.calls=0
        self.graph=None
        self.stage=stage
        by_shape=defaultdict(list)
        self.vectors=[]
        for p in self.model:
            if p.ndim<2:
                self.vectors.append(p)
            else:
                prior=book.get(id(p))
                same=prior is not None and prior[0]() is p
                by_shape[tuple(p.shape),same].append(p)
        self.groups=list(by_shape.values())
        self.rules=[]
        for (_,same),ps in by_shape.items():
            before=torch.stack([book[id(p)][1] for p in ps]) if same else None
            self.rules.append(self.block(batch(ps),mode,batches,before))
        x=self.groups[0][0]
        self.vector_rate=-self.rate*cubic(x.new_ones(()))*(.25 if stage else 1.)
        self.total=x.new_zeros(7,dtype=torch.float64)
        self.peak,self.early=self.total.clone(),self.total.clone()
        self.audit=[self.total.new_zeros(len(ps),len(self.block.columns)) for ps in self.groups]
        self.bound=self.total.new_zeros(2)

    @torch.no_grad()
    def snapshot(self):
        book={}
        for ps,rule in zip(self.groups,self.rules,strict=True):
            values=rule.export(self.calls)
            for p,v in zip(ps,values.unbind(),strict=True):
                assert v.numel()==2*(p.shape[0]+p.numel()//p.shape[0])
                book[id(p)]=(ref(p),v)
        return book

    @torch.no_grad()
    def close(self):
        a=self.finish()
        book=self.snapshot()
        carried=[p for ps,rule in zip(self.groups,self.rules,strict=True)
                 if rule.prior is not None for p in ps]
        max_error,match=torch.stack([r.worst for r in self.rules]).amax(0).tolist()
        diag={}
        if carried:
            stats=torch.cat([arr for arr,rule in zip(self.audit,self.rules,strict=True)
                             if rule.prior is not None])
            diag=dict(zip(self.block.columns,(stats.mean(0)/self.calls).tolist(),strict=True))
        size=sum(t.nbytes for _,t in book.values())
        return book,dict(state=size,matrices=len(book),steps=a["steps"],carried=len(carried),
                         gradient_work=a["mean"]["gradient_work"],uphill=a["mean"]["uphill"],
                         proposal_violation=a.get("violation",0.),proposal_uphill=a.get("negative",0.),
                         max_energy_excess=max_error,max_length_error=match,proposal=diag)
