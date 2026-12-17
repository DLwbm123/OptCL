"""Attribution controls for the signed metric when the joint work is fixed."""
from pathlib import Path
import sys
from weakref import ref
import torch

root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"matrix_work_conservation_v215"))
from normed import Block,Grouped as Original,Base,inner,batch,multiplier
from matrix_signed_metric_v209.optimizer import Metric,tr


def length(d):
    return inner(d,d).sqrt()


class Proposal(Block):
    def __init__(self,w,mode,batches,prior=None):
        self.branch=mode
        if mode=="age":
            self.metric=Metric(w.device,w.dtype)
            self.scale=1.
            self.prior=prior
            self.worst=w.new_zeros(2)
        else:
            super().__init__(w,"restore",batches,prior)

    def candidate(self,w,g,lr,cfg):
        if self.branch=="restore":
            d,b,s=self.propose(w,g,lr,cfg["rate"],cfg["target"])
            return d,b,s,d
        swap=g.shape[1]>g.shape[2]
        x=tr(g).contiguous() if swap else g
        y=-lr*(self.metric(x)@x)
        native=tr(y) if swap else y
        if self.branch=="age":
            b=(-inner(g,native)).clamp_min(0.)
            d=native if self.prior is None else native/(1.+self.prior.unsqueeze(-1))
            return d,b,None,d
        d,b,s=self.propose(w,g,lr,cfg["rate"],cfg["target"])
        if self.prior is None:
            return d,b,s,d
        if self.branch=="work":
            factor=(-inner(g,d)).clamp_min(0.)/b.clamp_min(1.e-24)
        else:
            assert self.branch=="length"
            factor=length(d)/length(native).clamp_min(1.e-20)
        return d,b,s,factor*native


class Grouped(Original):
    block=Proposal

    @torch.no_grad()
    def __init__(self,params,stage,plan,mode,batches,book):
        assert mode in ("restore","work","length","age")
        Base.__init__(self,params,stage,plan,mode,batches,book)
        self.mode=mode
        self.sums=self.total.new_zeros(len(self.names))
        self.check=self.total.new_zeros(len(self.guards))
        self.match=self.total.new_zeros(2)

    @torch.no_grad()
    def snapshot(self):
        if self.mode!="age":
            return super().snapshot()
        book={}
        for ps,r in zip(self.groups,self.rules,strict=True):
            age=(r.prior+1 if r.prior is not None else ps[0].new_ones(len(ps),1))
            for p,a in zip(ps,age.unbind(),strict=True):
                book[id(p)]=(ref(p),a)
        return book

    def kernel(self):
        queue,measure,probes=[],[],[]
        for ps,rule,audit in zip(self.groups,self.rules,self.audit,strict=True):
            w,g=batch(ps),batch(ps,True)
            d,work,stats,alternative=rule.candidate(w,g,self.rate,self.plan)
            if stats is not None:
                probes.append(stats)
                audit.add_(stats.double())
            queue.append((ps,w,d,g,rule.prior is not None,alternative))
            measure.append(torch.cat((work,-inner(g,d)),-1).flatten(1))
        if probes:
            stats=torch.cat(probes)
            extremes=torch.stack([stats[:,7].max(),-stats[:,4].min()])
            self.bound.copy_(torch.maximum(self.bound,extremes.double()))
        work,projected=torch.cat(measure).double().sum(0).unbind()
        gain=multiplier(work,projected) if self.stage else torch.ones_like(work)
        mask=(projected<=1.e-24)&(work>1.e-24)
        shared,fresh,errors=[],[],[]
        for ps,w,d,g,prior,alt in queue:
            alpha=gain.to(d)
            result=w+alpha*alt
            for p,r in zip(ps,result.unbind(),strict=True):
                p.copy_(r.view_as(p))
            x=result-w
            target=alpha*d
            cost=(inner(g,x)-inner(g,target)).abs()
            count=length(target)
            size=(length(x)-count).abs()
            errors.append(torch.cat([cost,size,count,-inner(g,x-alpha*alt)],-1).flatten(1))
            (shared if prior else fresh).append(torch.cat([inner(x,x),inner(g,g),-inner(g,x)],-1).flatten(1))

        def totals(records):
            return torch.cat(records).double().sum(0) if records else self.total.new_zeros(3)
        old,new=totals(shared),totals(fresh)
        a,b,c=(old+new).unbind()
        ratio=c/work.clamp_min(1.e-24)
        err=(gain*projected-work).abs()/work.clamp_min(1.e-24)
        ew,el,scale,fp=torch.cat(errors).double().sum(0).unbind()
        rounding=fp.abs()/work.clamp_min(1.e-24)
        matched=torch.stack([ew/work.clamp_min(1.e-24),el/scale.clamp_min(1.e-24)])
        self.match.copy_(torch.maximum(self.match,matched))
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
        book,x=super().close()
        x["work_match"],x["length_match"]=self.match.tolist()
        if self.mode=="age":
            x["proposal"]={}
        return book,x
