"""Use the projected cross-task discrimination gradient to steer the accepted step."""
import torch
from torch.nn import functional as F
from response_optimizer.temporal import DualStep
from response_optimizer.portfolio import build
from response_optimizer.frame import carry
from risk import history,slope,new_value
from steer import remember,steer,summary


@torch.enable_grad()
def pullback(model,params,loader,x,grad):
    """Stream the VJP once, keeping Adam moments and existing .grad attributes untouched."""
    model.eval()
    acc=[torch.zeros_like(p) for p in params]
    pos=0
    discrepancies=0
    output=[]
    hook=model.fc.register_forward_pre_hook(lambda mod,z:output.append(z[0]))
    try:
        for batch,_ in loader():
            last=pos+len(batch)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                model(batch)
            features=output.pop()
            discrepancies+=(features.detach().float()!=x[pos:last]).sum()
            f=F.normalize(features.double(),dim=1)
            deriv=torch.autograd.grad(f,params,grad_outputs=grad[pos:last])
            for v,g in zip(acc,deriv):
                v.add_(g)
            pos=last
    finally:
        hook.remove()
    assert pos==len(x)
    return torch.cat([v.flatten() for v in acc]),float(discrepancies/x.numel())


class Guided(DualStep):
    @torch.no_grad()
    def __init__(self,model,panel,loader,labels,book,mode,base):
        super().__init__(model,panel,loader)
        self.book,self.labels,self.mode=book,labels,mode
        self.base=base
        self.order=[[i for i,(_,_,j) in enumerate(self.anchor) if j==b] for b in range(3)]
        self.params=[self.anchor[i][0] for block in self.order for i in block]
        self.sizes=[sum(self.anchor[i][0].numel() for i in b) for b in self.order]
        self.guide=None
        if model.fc.out_features>10:
            self.old=history(base)
            self.entry=F.normalize(self.x.double(),dim=1)
            partial,self.basis,self.measurement=slope(self.entry,labels,self.old,mode=="ambient")
            self.guide,frac=pullback(model,self.params,loader,self.x,partial)
            self.measurement["vjp_mismatch"]=frac

    def allocation(self,points):
        a,expected,log=super().allocation(points)
        self.rates=a
        return a,expected,log

    @torch.no_grad()
    def write(self,proposal):
        rows=[]
        rounded=[]
        for b,(indices,goal) in enumerate(zip(self.order,self.guide.split(self.sizes))):
            d=torch.cat([(proposal[i].double()-self.anchor[i][1].double()).flatten() for i in indices])
            a=float(self.rates[b])
            memory=self.book[b] if self.mode!="open" else None
            result=steer(d,a,goal,memory,self.mode=="mirror")
            if result is None:
                continue
            tensor,diagnostic=result
            rows.append(diagnostic)
            parts=tensor.split([self.anchor[i][0].numel() for i in indices])
            for part,i in zip(parts,indices):
                p,origin,_=self.anchor[i]
                p.copy_(origin.double()+part.view_as(p))
            actual=torch.cat([(self.anchor[i][0].double()-self.anchor[i][1].double()).flatten()
                              for i in indices])
            rounded.append((tensor-actual).square().sum())
        report=summary(rows)
        if rows:
            report["rounding"]=float(sum(rounded).sqrt())/report["radius"]
        return report

    @torch.no_grad()
    def commit(self,candidate,logits,measure,points):
        final=getattr(self,"n",0)==14
        saved=None if self.guide is None or final else [p.clone() for p,_,_ in self.anchor]
        report={}
        def correction():
            if self.guide is not None:
                test=lambda x:new_value(x,self.entry,self.basis,self.labels,self.old)
                if final:
                    report["before"]=test(measure())
                report.update(self.write(self.q if final else saved))
                if final:
                    out=measure()
                    report["after"]=test(out)
                    return out
            return measure()
        slow,log=super().commit(candidate,logits,correction,points)
        if report:
            log["steering"]=report
        if final:
            if self.guide is not None:
                log["entry"]=self.measurement
            if self.model.fc.out_features<100 and self.mode!="open":
                past=carry(self.base,self.x,slow,self.labels,True)[0] if self.guide is not None else self.base
                z=F.normalize(slow.double(),dim=1)
                dx,_,report2=slope(z,self.labels,history(past))
                g,frac=pullback(self.model,self.params,self.loader,slow,dx)
                report2["vjp_mismatch"]=frac
                log["memory"]=report2
                for j,v in enumerate(g.split(self.sizes)):
                    self.book[j]=remember(v,self.book[j])
            log["stored"]=sum(p.nbytes for p in self.book if p is not None)
        return slow,log

    @torch.no_grad()
    def activate(self,s,slow,measure):
        def deployment():
            # Apply the original exposure to the residual from the corrected long-term state.
            for accepted,q,(p,_,_) in zip(self.accepted,self.q,self.anchor):
                p.copy_(accepted).lerp_(q,s)
            return measure()
        return super().activate(s,slow,deployment)


def factory():
    book=[None]*3
    def make(seq,model,panel,ids,base,arm):
        if model.fc.out_features==10:
            book[:]=[None]*3
        if arm not in ("tangent","open","mirror","ambient"):
            return build(seq,arm,model,panel)
        labels=seq.lut[seq.train.y[ids]]
        return Guided(model,panel,lambda:seq.train.batches(ids),labels,book,arm,base)
    return make
