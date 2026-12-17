"""Separate the radius from allocation, holding the signed direction rule fixed."""
import sys
from pathlib import Path
import torch

root=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(root/"matrix_dual_transfer_v210"),str(root)]
from batcher import Grouped as Base,Rule,inner,tr,batch
from matrix_signed_metric_v209.optimizer import accumulate,dot


def reserve(lost,work):
    """Maximize b*work on [1,2] with (b^2-1)*work <= lost. Use 1 on zero work."""
    b=(1.+lost/work.clamp_min(1.e-30)).sqrt().clamp_max(2.)
    return torch.where(work>0,b,torch.ones_like(b))


class Block(Rule):
    columns=("active","zero","unprotected_work","proposed_work","relative_work",
             "constraint","relative_length","violation","radius","actual_length",
             "predicted_energy","left_fraction","right_fraction","energy")

    @torch.no_grad()
    def __init__(self,w,mode,batches,prior=None):
        super().__init__(w,"full",batches,prior)
        self.natural=mode in ("natural","combined")
        self.worst=w.new_zeros(2)

    def propose(self,w,g,lr,base,rms):
        accumulate(self.current,g)
        swap=w.size(-2)>w.size(-1)
        x=tr(g).contiguous() if swap else g
        raw=-lr*(self.metric(x)@x)
        size=inner(raw,raw).sqrt() if self.natural else lr/base*rms*w[0].numel()**.5
        if not self.natural:
            raw=raw*(size/inner(raw,raw).sqrt().clamp_min(1.e-20))
        native=tr(raw) if swap else raw
        work=(-inner(g,native)).clamp_min(0.)
        if self.prior is None:
            return native,work,None

        risk,energy=self.response(w)
        p,r=self.inward(g),self.inward(risk)
        if swap:
            p,r=tr(p),tr(r)
        r=r/inner(r,r).sqrt().clamp_min(1.e-20)
        a=self.metric(p)
        y,v=a@p,a@r
        price=(-inner(r,y)).clamp_min(0.)/inner(r,v).clamp_min(1.e-20)
        z=y+price*v
        nz=inner(z,z).sqrt()
        u=z/torch.maximum(nz,inner(y,y).sqrt()).clamp_min(1.e-20)
        d=-self.outward(tr(u) if swap else u)
        delta=size*d
        gain=-inner(g,delta)
        constraint=-inner(r,u)
        left,right=self.read(d)
        quad=(dot(left,left)+dot(right,right)).unsqueeze(-1)
        ratio=-inner(g,d)/inner(g,g).sqrt().clamp_min(1.e-20)
        length=inner(d,d).sqrt()
        # Normalized analytic bound. Measure actual rounding separately.
        actual=(w+delta)-w
        e=actual-delta
        error=inner(e,e).sqrt()/(torch.finfo(w.dtype).eps*
                (inner(w,w).sqrt()+inner(delta,delta).sqrt()).clamp_min(1.e-24))
        self.worst.copy_(torch.maximum(self.worst,torch.stack(((quad-1.).amax(),error.amax()))))
        stats=torch.cat([(price>0).to(w),(nz<=1.e-20).to(w),work,gain,ratio,constraint,length,
                         constraint,torch.ones_like(gain)*size,inner(actual,actual).sqrt(),quad,
                         self.left_fraction.unsqueeze(-1),self.right_fraction.unsqueeze(-1),energy],-1)
        return delta,work,stats.flatten(1)


class Grouped(Base):
    block=Block
    names=("carried_base","carried_proposed","not_spent","fresh_base","factor","fresh_allocated",
           "carried_norm","fresh_norm","carried_actual","fresh_actual")

    @torch.no_grad()
    def __init__(self,params,stage,plan,mode,batches,book):
        assert mode in ("full","natural","reserve","combined")
        super().__init__(params,stage,plan,mode,batches,book)
        self.transfer=mode in ("reserve","combined")
        self.sums=self.total.new_zeros(len(self.names))
        self.check=self.total.new_zeros(2)

    def kernel(self):
        details,probes,totals,pending=[],[],[],[]
        def write(ps,w,g,d):
            result=w+d
            for p,r in zip(ps,result.unbind(),strict=True):
                p.copy_(r.view_as(p))
            actual=result-w
            values=torch.cat([inner(actual,actual),inner(g,g),-inner(g,actual)],-1).flatten(1)
            details.append(values)
            return values
        for ps,rule,audit in zip(self.groups,self.rules,self.audit,strict=True):
            w,g=batch(ps),batch(ps,True)
            d,work,stats=rule.propose(w,g,self.rate,self.plan["rate"],self.plan["target"])
            if stats is None:
                pending.append((ps,w,g,d,work))
                continue
            audit.add_(stats.double())
            probes.append(stats)
            values=write(ps,w,g,d)
            ref,spent=stats[:,2],stats[:,3]
            totals.append(torch.stack((ref,spent,(ref-spent).clamp_min(0.),values[:,0],values[:,2]),1))

        zero=self.total.new_zeros(())
        if probes:
            stats=torch.cat(probes)
            extremes=torch.stack([stats[:,7].max(),-stats[:,4].min()])
            self.bound.copy_(torch.maximum(self.bound,extremes.double()))
            base,used,lost,cnorm,ca=torch.cat(totals).double().sum(0).unbind()
        else:
            base=used=lost=cnorm=ca=zero
        if pending:
            fresh=torch.cat([a[-1].flatten() for a in pending]).double().sum()
            b=reserve(lost,fresh) if self.transfer else torch.ones_like(fresh)
            updated=[write(ps,w,g,d*b.to(d)) for ps,w,g,d,_ in pending]
            fnorm,_,fa=torch.cat(updated).double().sum(0).unbind()
        else:
            fresh=fnorm=fa=zero
            b=torch.ones_like(zero)

        self.sums.add_(torch.stack([base,used,lost,fresh,b,fresh*b,cnorm.sqrt(),fnorm.sqrt(),ca,fa]))
        slack=((b.square()-1.)*fresh-lost).clamp_min(0.)/(lost+fresh).clamp_min(1.e-30)
        self.check.copy_(torch.maximum(self.check,torch.stack([slack,b])))
        for p in self.vectors:
            p.add_(p.grad*self.vector_rate)
        a,b,c=torch.cat(details).double().sum(0).unbind()
        cos=c/(a*b).clamp_min(1.e-48).sqrt()
        record=torch.stack([a.sqrt(),cos,cos,(b>0).double(),(c<0).double(),c,c])
        self.total.add_(record)
        self.peak.copy_(torch.maximum(self.peak,record))

    @torch.no_grad()
    def close(self):
        book,s=super().close()
        s["rounding_units"]=s.pop("max_length_error")
        s["allocation"]=dict(zip(self.names,(self.sums/self.calls).tolist(),strict=True))
        s["overspend"],s["peak_multiplier"]=self.check.tolist()
        return book,s
