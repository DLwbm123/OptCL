"""Batch equal-shaped parameter blocks in the original fixed-shape benchmark."""
from pathlib import Path
import sys
import torch
from native import Rule,inner

root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"cifar_transfer_v180"))
from shared import Matrix as Base,Spectral,loop,original


def batch(params,grad=False):
    return torch.stack([(p.grad if grad else p).reshape(p.shape[0],-1) for p in params])


class Operator(Spectral):
    block=Rule

    def __init__(self,model,stage,plan,mode,batches,prior):
        super().__init__(model,stage,plan)
        assert (prior is None)==(stage==0)
        before=prior if stage else [None]*len(self.groups)
        self.rules=[self.block(batch(ps),mode,batches,q) for ps,q in zip(self.groups,before,strict=True)]
        self.audit=[self.total.new_zeros(len(ps),len(self.block.columns)) for ps in self.groups]
        self.bound=self.total.new_zeros(2)
        self.stage=stage

    def kernel(self):
        values,probes=[],[]
        for ps,rule,audit in zip(self.groups,self.rules,self.audit,strict=True):
            w,g=batch(ps),batch(ps,True)
            z,stats=rule.update(w,g,self.rate,self.plan["rate"],self.plan["target"])
            if stats is not None:
                audit.add_(stats.double())
                probes.append(stats)
            for p,r in zip(ps,z.unbind(0),strict=True):
                p.copy_(r.view_as(p))
            d=z-w
            values.append(torch.cat([inner(d,d),inner(g,g),-inner(g,d)],-1).flatten(1))
        for p in self.vectors:
            p.add_(p.grad*self.vector_rate)
        if probes:
            stats=torch.cat(probes)
            extremes=torch.stack([stats[:,7].max(),-stats[:,4].min()])
            self.bound.copy_(torch.maximum(self.bound,extremes.double()))
        a,b,c=torch.cat(values).double().sum(0).unbind()
        cos=c/(a*b).clamp_min(1.e-48).sqrt()
        record=torch.stack([a.sqrt(),cos,cos,(b>0).double(),(c<0).double(),c,c])
        self.total.add_(record)
        self.peak.copy_(torch.maximum(self.peak,record))

    def finish(self):
        data=super().finish()
        data["scale"]=self.rules[0].scale
        data["gradient_only"]=True
        if self.stage:
            stats={p:dict(zip(self.block.columns,row,strict=True))
                   for ps,sums in zip(self.groups,self.audit,strict=True)
                   for p,row in zip(ps,(sums/self.calls).tolist(),strict=True)}
            data["parts"]=[stats[p] for p in self.model.parameters() if p.ndim>1]
            data["violation"],data["negative"]=self.bound.tolist()
        return data


class Matrix(Base):
    operator=Operator

    def __init__(self,model,task,state,stage,book):
        super().__init__(model,task,state,stage,book)
        assert not self.private
        self.op=self.operator(model,stage,state.plan,state.rule,state.batches,
                              getattr(state,"profiles",None))

    @torch.no_grad()
    def finish(self):
        data=super().finish()
        self.state.profiles=[q.export(self.op.calls) for q in self.op.rules]
        data["optimizer_history"]=sum(q.nbytes for q in self.state.profiles)
        data["profiles"]=[dict(columns=q.shape[-1],matrices=len(q),
                               norm=float(q.norm(dim=-1).mean())) for q in self.state.profiles]
        return data
