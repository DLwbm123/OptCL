"""One common multiplier, independent of matrix identity, layer type, or parameter age."""
from pathlib import Path
import sys
import torch

root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"matrix_work_split_v212"))
from radii import Block as Previous,Base,batch,inner
from matrix_signed_metric_v209.optimizer import finish,unpack


def normalize(prior,m,n):
    a,b,l,r=unpack(prior,m,n)
    count=a.sum(-1,keepdim=True).clamp_min(1.e-12)
    unit=count.rsqrt()
    return torch.cat([a/count,b/count,l*unit,r*unit],-1)


def multiplier(work,projected):
    return torch.where((projected>1.e-24)&(work>1.e-24),work/projected.clamp_min(1.e-24),1.)


class Block(Previous):
    def __init__(self,w,mode,batches,prior=None):
        self.archive=prior
        if prior is not None and mode in ("average","average_restore"):
            prior=normalize(prior,*w.shape[-2:])
        super().__init__(w,"natural",batches,prior)

    @torch.no_grad()
    def export(self,calls):
        # Never feed a normalized prior back as a sum.
        return finish(self.current,calls,self.archive)


class Grouped(Base):
    block=Block
    names=("work","projected","actual","ratio","gain","shared_actual","fresh_actual",
           "shared_norm","fresh_norm")
    guards=("peak_gain","relative_error","rounding_error","fallback")

    @torch.no_grad()
    def __init__(self,params,stage,plan,mode,batches,book):
        assert mode in ("natural","average","restore","average_restore")
        super().__init__(params,stage,plan,mode,batches,book)
        self.conserve=mode in ("restore","average_restore")
        self.sums=self.total.new_zeros(len(self.names))
        self.check=self.total.new_zeros(len(self.guards))

    def kernel(self):
        queue,measure,probes=[],[],[]
        for ps,rule,audit in zip(self.groups,self.rules,self.audit,strict=True):
            w,g=batch(ps),batch(ps,True)
            d,work,stats=rule.propose(w,g,self.rate,self.plan["rate"],self.plan["target"])
            if stats is not None:
                probes.append(stats)
                audit.add_(stats.double())
            queue.append((ps,w,d,g,stats is not None))
            measure.append(torch.cat((work,-inner(g,d)),-1).flatten(1))
        if probes:
            stats=torch.cat(probes)
            extremes=torch.stack([stats[:,7].max(),-stats[:,4].min()])
            self.bound.copy_(torch.maximum(self.bound,extremes.double()))
        work,projected=torch.cat(measure).double().sum(0).unbind()
        gain=multiplier(work,projected) if (self.conserve and probes) else torch.ones_like(work)
        mask=(projected<=1.e-24)&(work>1.e-24)
        shared,fresh=[],[]
        for ps,w,d,g,prior in queue:
            result=w+gain.to(d)*d
            for p,r in zip(ps,result.unbind(),strict=True):
                p.copy_(r.view_as(p))
            x=result-w
            (shared if prior else fresh).append(torch.cat([inner(x,x),inner(g,g),-inner(g,x)],-1).flatten(1))

        def totals(records):
            return torch.cat(records).double().sum(0) if records else self.total.new_zeros(3)
        old,new=totals(shared),totals(fresh)
        a,b,c=(old+new).unbind()
        ratio=c/work.clamp_min(1.e-24)
        err=(gain*projected-work).abs()/work.clamp_min(1.e-24) if self.conserve else torch.zeros_like(work)
        rounding=(c-gain*projected).abs()/work.clamp_min(1.e-24)
        self.check.copy_(torch.maximum(self.check,torch.stack([gain,err,rounding,mask.double()])))
        self.sums.add_(torch.stack([work,projected,c,ratio,gain,old[2],new[2],old[0].sqrt(),new[0].sqrt()]))
        for p in self.vectors:
            p.add_(p.grad*self.vector_rate)
        cos=c/(a*b).clamp_min(1.e-48).sqrt()
        record=torch.stack([a.sqrt(),cos,cos,(b>0).double(),(c<0).double(),c,c])
        self.total.add_(record)
        self.peak.copy_(torch.maximum(self.peak,record))

    @torch.no_grad()
    def close(self):
        book,z=super().close()
        z["proposal_rounding"]=z.pop("max_length_error")
        z["budget"]=dict(zip(self.names,(self.sums/self.calls).tolist(),strict=True))
        z["limits"]=dict(zip(self.guards,self.check.tolist(),strict=True))
        assert z["limits"]["peak_gain"]<=self.plan["max_gain"] and z["limits"]["fallback"]==0
        return book,z
