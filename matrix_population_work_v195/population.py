"""Constrain the component of work due to moving every current example together."""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"cifar_transfer_v180"))
from shared import Matrix as Base,Spectral,loop,original
from geometry import inner,tr


def average_input(module,x):
    x=x.detach().mean(0,keepdim=True)
    if isinstance(module,torch.nn.Conv2d):
        assert module.groups==1 and module.padding_mode=="zeros"
        return F.unfold(x,module.kernel_size,module.dilation,module.padding,module.stride)[0].T
    return x.reshape(-1,x.shape[-1])


def common(module,avg,d):
    total=d.detach().sum(0)
    if isinstance(module,torch.nn.Conv2d):
        return total.flatten(1)@avg
    return total.reshape(-1,total.shape[-1]).T@avg


class Capture:
    """Use the first gradient-bearing training call in each step. Do not touch replay."""
    def __init__(self,model):
        self.pending,self.ready=set(),set()
        self.handles=[]
        self.values={}
        for module in model.modules():
            if isinstance(module,(torch.nn.Conv2d,torch.nn.Linear)):
                p=module.weight
                assert p not in self.values
                self.values[p]=torch.zeros_like(p.reshape(p.shape[0],-1))
                self.handles.append(module.register_forward_hook(self.start))
        assert set(self.values)==set(p for p in model.parameters() if p.ndim>1)

    def start(self,module,args,output):
        p=module.weight
        if not module.training or not output.requires_grad or p in self.pending:
            return
        self.pending.add(p)
        avg=average_input(module,args[0])
        def collect(d):
            self.values[p].copy_(common(module,avg,d))
            self.ready.add(p)
        output.register_hook(collect)

    def consume(self):
        assert self.pending==self.ready==set(self.values)
        self.pending.clear()
        self.ready.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()
        assert not self.pending and not self.ready


def solve(g,c,fraction,metric):
    swap=g.size(-2)>g.size(-1)
    x,h=(tr(g),tr(c)) if swap else (g,c)
    a=metric(x)
    y=a@x
    diff=h-fraction*x
    q=diff/inner(diff,diff).sqrt().clamp_min(1.e-20)
    v=a@q
    alpha=inner(q,y).clamp_min(0)/inner(q,v).clamp_min(1.e-20)
    z=y-alpha*v
    raw=inner(y,y).sqrt().clamp_min(1.e-20)
    size=inner(z,z).sqrt()
    u=torch.where(size>1.e-6*raw,z/size.clamp_min(1.e-20),0.)
    pre=y/raw
    stats=torch.cat(((alpha>0).to(x),(size<=1.e-6*raw).to(x),inner(pre,x),inner(pre,h),
                     inner(u,x),inner(u,h),inner(pre,u),inner(q,u)),-1).flatten(1)
    return (tr(u) if swap else u),stats


class Operator(Spectral):
    @torch.no_grad()
    def __init__(self,model,stage,plan,rule):
        super().__init__(model,stage,plan)
        self.capture=Capture(model)
        self.fraction=plan["candidates"][rule]
        self.bound=self.total.new_zeros(2)
        self.audit=[self.total.new_zeros(len(ps),7) for ps in self.groups]
        assert all(all(p.shape==ps[0].shape for p in ps) for ps in self.groups)

    def kernel(self):
        values,probes=[],[]
        for ps,audit in zip(self.groups,self.audit,strict=True):
            w=torch.stack([p.reshape(p.size(0),-1) for p in ps])
            g=torch.stack([p.grad.reshape(p.size(0),-1) for p in ps])
            c=torch.stack([self.capture.values[p] for p in ps])
            u,stats=solve(g,c,self.fraction,self.metric)
            probes.append(stats)
            audit.add_(stats[:,:7].double())
            nominal=self.rate/self.plan["rate"]*self.plan["target"]*w[0].numel()**.5
            updated=w-nominal*u
            for p,r in zip(ps,updated.unbind(0),strict=True):
                p.copy_(r.view_as(p))
            d=updated-w
            values.append(torch.cat([inner(d,d),inner(g,g),-inner(g,d)],-1).flatten(1))
        for p in self.vectors:
            p.add_(p.grad*self.vector_rate)
        allstats=torch.cat(probes)
        extremes=torch.stack([allstats[:,7].max(),-allstats[:,4].min()])
        self.bound.copy_(torch.maximum(self.bound,extremes.double()))
        a,b,c=torch.cat(values).double().sum(0).unbind()
        cos=c/(a*b).clamp_min(1.e-48).sqrt()
        record=torch.stack([a.sqrt(),cos,cos,(b>0).double(),(c<0).double(),c,c])
        self.total.add_(record)
        self.peak.copy_(torch.maximum(self.peak,record))

    def finish(self):
        self.capture.close()
        data=super().finish()
        stats={}
        columns=["active","zero","base_work","base_common","work","common","cos"]
        for ps,audit in zip(self.groups,self.audit,strict=True):
            for p,row in zip(ps,(audit/self.calls).tolist(),strict=True):
                stats[p]=dict(zip(columns,row,strict=True))
        data["parts"]=[stats[p] for p in self.model.parameters() if p.ndim>1]
        data["violation"],data["negative"]=self.bound.tolist()
        return data


class Matrix(Base):
    def __init__(self,model,task,state,stage,book):
        super().__init__(model,task,state,stage,book)
        if stage:
            self.op=Operator(model,stage,state.plan,state.rule)

    @torch.no_grad()
    def step(self):
        if self.stage:
            self.op.capture.consume()
        super().step()
