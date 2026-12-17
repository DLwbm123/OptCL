"""Fit the protected steps to native work in a weighted least-squares norm."""
from pathlib import Path
import sys
import torch

root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"matrix_direction_attribution_v217"))
from matching import Grouped as Previous,inner,batch


def fitted(w,p):
    """Inputs are per-block native work and protected work, both one-dimensional."""
    den=torch.where(w>0,w,torch.ones_like(w))
    total,shared=w.sum(),p.sum()
    moment=(p.square()/den).sum()
    bad=((w<=0)&(p!=0)).any() | ((total>0)&((shared<=0)|(moment<=0)))
    gain=torch.where(moment>0,shared/moment.clamp_min(1.e-100),torch.ones_like(total))
    ideal=torch.where(shared>0,total/shared.clamp_min(1.e-100),torch.ones_like(total))
    return total,shared,moment,gain,ideal,bad


class Grouped(Previous):
    names=("work","projected","actual","ratio","gain","shared_actual","fresh_actual",
           "shared_norm","fresh_norm","moment","conservation_gain","retained","fit_loss","restore_loss")
    guards=("peak_gain","relative_error","rounding_error","fallback","excess","worse","uphill_fraction")

    @torch.no_grad()
    def __init__(self,params,stage,plan,mode,batches,book):
        assert mode in ("fit","age_fit")
        super().__init__(params,stage,plan,"age" if mode=="age_fit" else "restore",batches,book)

    def kernel(self):
        queue,measure,probes=[],[],[]
        for ps,rule,audit in zip(self.groups,self.rules,self.audit,strict=True):
            w,g=batch(ps),batch(ps,True)
            d,work,stats,_=rule.candidate(w,g,self.rate,self.plan)
            if stats is not None:
                probes.append(stats)
                audit.add_(stats.double())
            queue.append((ps,w,d,g,rule.prior is not None))
            measure.append(torch.cat((work,-inner(g,d)),-1).flatten(1))
        if probes:
            stats=torch.cat(probes)
            extremes=torch.stack([stats[:,7].max(),-stats[:,4].min()])
            self.bound.copy_(torch.maximum(self.bound,extremes.double()))
        weights,part=torch.cat(measure).double().unbind(1)
        work,projected,q,gain,whole,bad=fitted(weights,part)
        if not self.stage:
            gain=torch.ones_like(gain)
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
        den=work.clamp_min(1.e-100)
        err=(gain*q-projected).abs()/den
        rounding=(c-gain*projected).abs()/den
        retained=gain*projected/den
        relative=torch.where(weights>0,weights,torch.ones_like(weights))
        loss=((gain*part-weights).square()/relative).sum()/den
        original=((whole*part-weights).square()/relative).sum()/den
        checks=torch.stack([gain,err,rounding,bad.double(),retained-1.,loss-original,
                            (-part).clamp_min(0.).sum()/den])
        self.check.copy_(torch.maximum(self.check,checks))
        self.sums.add_(torch.stack([work,projected,c,c/den,gain,old[2],new[2],old[0].sqrt(),
                                    new[0].sqrt(),q,whole,retained,loss,original]))
        for p in self.vectors:
            p.add_(p.grad*self.vector_rate)
        cos=c/(a*b).clamp_min(1.e-48).sqrt()
        record=torch.stack([a.sqrt(),cos,cos,(b>0).double(),(c<0).double(),c,c])
        self.total.add_(record)
        self.peak.copy_(torch.maximum(self.peak,record))

    @torch.no_grad()
    def close(self):
        book,x=super().close()
        del x["work_match"],x["length_match"]
        return book,x
