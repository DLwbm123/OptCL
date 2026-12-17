"""Constrain displacement of a source midpoint along the current separation axis."""
from pathlib import Path
import sys
import torch
from torch import nn

root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"matrix_population_work_v195"))
from population import Operator as Work, Base, Spectral, solve, loop, original
sys.path.insert(0,str(root/"matrix_mean_v174"))
from moment import input_sum


def normal(w,a,b):
    # The output mean difference cancels any shared affine bias.
    axis=w@(a-b)
    axis=axis-axis.mean()
    return axis[:,None]*(.5*(a+b))[None,:]


class Signals:
    def __init__(self,model,stage,state):
        self.stage=stage
        self.archive=state.rule=="stored"
        self.params=[p for p in model.parameters() if p.ndim>1]
        self.current={p:p.new_zeros(p[0].numel()) for p in self.params}
        self.other={p:torch.zeros_like(v) for p,v in self.current.items()}
        self.values=self
        if self.archive and stage:
            for p,b in zip(self.params,state.centers,strict=True):
                self.other[p].copy_(b)
        self.sums={p:torch.zeros_like(v) for p,v in self.current.items()} if self.archive else {}
        self.total=0
        self.calls={p:0 for p in self.params}
        self.hooks=[]
        for m in model.modules():
            if isinstance(m,(nn.Linear,nn.Conv2d)):
                self.hooks.append(m.register_forward_pre_hook(self.observe))
        assert len(self.hooks)==len(self.params)
        self.probe=None
        if stage+1 in state.plan["audit"]:
            self.last=self.params[-1]
            self.probe=torch.zeros_like(self.last)

    def observe(self,module,inputs):
        if not module.training or not torch.is_grad_enabled():
            return
        p=module.weight
        count=self.calls[p]
        self.calls[p]+=1
        if count and self.archive:
            return
        assert count<2
        with torch.no_grad():
            x,n=input_sum(module,inputs[0].detach())
            if not count:
                self.n=n
                self.current[p].copy_(x/n)
            else:
                self.other[p].copy_(x/n)

    @torch.no_grad()
    def consume(self,final):
        assert set(self.calls.values())=={2 if self.stage else 1}
        for p in self.params:
            self.calls[p]=0
        if final:
            if self.archive:
                self.total+=self.n
                for p,v in self.sums.items():
                    v.add_(self.current[p],alpha=self.n)
            if self.probe is not None:
                v=-self[self.last]
                self.probe.add_(v/v.norm().clamp_min(1.e-20))

    def __getitem__(self,p):
        # Work.solve with fraction=0 enforces <negative normal,Y> <= 0.
        return -normal(p.view(p.size(0),-1),self.current[p],self.other[p])

    def close(self):
        for h in self.hooks:
            h.remove()
        assert not any(self.calls.values())

    def update(self,state):
        if not self.archive or self.stage+1==state.task.n_chunks:
            return 0
        assert self.total==state.info["train"][self.stage]
        data=[]
        for p in self.params:
            x=self.sums[p]/self.total
            data.append((self.stage*self.other[p]+x)/(self.stage+1))
        state.centers=data
        return sum(v.nbytes for v in data)


class Operator(Work):
    def __init__(self,model,stage,plan,signals):
        Spectral.__init__(self,model,stage,plan)
        self.capture=signals
        self.fraction=0.
        self.bound=self.total.new_zeros(2)
        self.audit=[self.total.new_zeros(len(ps),7) for ps in self.groups]


class Matrix(Base):
    def __init__(self,model,task,state,stage,book):
        super().__init__(model,task,state,stage,book)
        self.signals=Signals(model,stage,state)
        if stage:
            self.op=Operator(model,stage,state.plan,self.signals)

    @torch.no_grad()
    def step(self):
        self.signals.consume(self.op.calls>=(self.state.plan["epochs"]-1)*self.state.batches)
        super().step()

    @torch.no_grad()
    def finish(self):
        data=super().finish()
        if not self.stage:
            self.signals.close()
        data["optimizer_history"]=self.signals.update(self.state)
        self.probe=self.signals.probe
        return data
