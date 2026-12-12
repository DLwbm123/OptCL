"""Fit the row extension during optimization, or shadow the unmodified trajectory."""
import torch
from response_optimizer.step import contrast
from response_optimizer.temporal import DualStep
from response_optimizer.portfolio import PROFILE,MEAN_EXPOSURE,build
from centers import fit


class Anchored(DualStep):
    def __init__(self,model,panel,loader,labels,book,mode):
        super().__init__(model,panel,loader)
        self.book=book
        self.labels=labels%10
        self.mode=mode
        if mode=="fixed":
            self.rules=PROFILE[int(bool(book))]
            self.exposure=MEAN_EXPOSURE

    def proposal(self,candidate):
        if self.mode=="fixed":
            return None
        return super().proposal(candidate)

    def allocation(self,points):
        if self.mode=="fixed":
            a=self.rules[self.n-1]
            return a,None,dict(a=a)
        return super().allocation(points)

    @torch.no_grad()
    def replace(self,x,teacher,final):
        fc=self.model.fc
        w,b,book,log=fit(x,self.labels,teacher,self.book,self.mode,final)
        if self.mode!="dual":
            if self.book:
                assert torch.equal(fc.weight[:-10],self.book["w"].T)
                assert torch.equal(fc.bias[:-10],self.book["b"])
            fc.weight[-10:].copy_(w.T)
            fc.bias[-10:].copy_(b)
        return log,book

    @torch.no_grad()
    def commit(self,candidate,logits,measure,points):
        slow,log=super().commit(candidate,logits,measure,points)
        final=self.n==15
        if self.mode!="dual" or final:
            log["base_fit"]=log.pop("fit")
            log["rows"],self.committed=self.replace(slow,contrast(logits[:,-10:]),final)
        if final:
            self.log=log
            if hasattr(self,"accepted_head") and self.mode!="dual":
                self.accepted_head=[v[-10:].clone() for v in self.model.fc.parameters()]
        return slow,log

    @torch.no_grad()
    def activate(self,s,slow,measure):
        live=super().activate(s,slow,measure)
        if s:
            self.log["live"],self.exposed=self.replace(live,self.target,True)
        else:
            self.log["live"]=self.log["rows"]
            self.exposed=self.committed
        self.book.update(self.committed)
        self.log["moment_bytes"]=sum(p.nbytes for p in self.book.values() if isinstance(p,torch.Tensor))
        return live


def factory():
    book={}
    def make(seq,model,panel,ids,base,arm):
        if model.fc.out_features==10:
            book.clear()
        if arm not in ("anchored","bare","silent","fixed","dual"):
            return build(seq,arm,model,panel)
        labels=seq.lut[seq.train.y[ids]]
        return Anchored(model,panel,lambda:seq.train.batches(ids),labels,book,arm)
    return make
