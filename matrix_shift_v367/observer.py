"""Causal diagnostics on total matrix gradients. Only scalar ratios leave the GPU."""
import math
import torch
from matrix_probe_v364.optimizer import WindowStep

NAMES=("log","relative","input","output","angle")


class Change:
    """Past weighted mean and unbiased trace variance, before consuming this block."""
    def __init__(self,offset=0):
        self.offset=offset
        self.ac=None
        self.past=None
        self.num=0

    def consume(self,t,x):
        if t<=self.offset:
            return
        if self.ac is None:
            self.ac=torch.zeros_like(x)
            self.sq=x.new_zeros(())
        self.ac.add_(x)
        self.sq.add_(torch.dot(x,x))
        if (t-self.offset)%5:
            return
        avg=self.ac*.2
        avg2=self.sq*.2
        self.ac.zero_()
        self.sq.zero_()
        z=None
        if self.past is None:
            self.past=avg
            self.s2=avg2
            self.nu=.2
        else:
            var=(self.s2-torch.dot(self.past,self.past)).clamp_min(0)/(1.-self.nu)
            diff=avg-self.past
            z=torch.dot(diff,diff)/((.2+self.nu)*var).clamp_min(1e-12)
            self.past.lerp_(avg,.25)
            self.s2.lerp_(avg2,.25)
            self.nu=.75*.75*self.nu+.25*.25*.2
        self.num+=1
        return z if self.num>4 else None


def describe(layout,state):
    log,angle,left,right=[],[],[],[]
    for ps,_ in layout:
        g=torch.stack([p.grad.flatten(1) for p in ps])
        m=state[ps[0]]["momentum"]
        power=g.square()
        n2=power.sum((1,2)).clamp_min(1e-30)
        rms=(n2/(g.size(1)*g.size(2))).log()*.5
        log.append(rms)
        right.append((power.sum(1)/n2[:,None]).sqrt().flatten())
        left.append((power.sum(2)/n2[:,None]).sqrt().flatten())
        den=n2.sqrt()*torch.linalg.vector_norm(m,dim=(1,2))
        angle.append((g*m).sum((1,2))/den.clamp_min(1e-30))
    x=torch.cat(log)
    return (x,x-x.mean(),torch.cat(right),torch.cat(left),torch.cat(angle))


class Observer(WindowStep):
    def __init__(self,params):
        super().__init__(params, strength=0.)
        self.measure={phase:[Change(phase) for _ in NAMES] for phase in (0,2,4)}
        self.traces={phase:[] for phase in self.measure}

    @torch.no_grad()
    def step(self,closure=None):
        if self.layout is None:
            self._prepare()
        tick=self.param_groups[0]["tick"]+1
        features=describe(self.layout,self.state)
        for phase,ops in self.measure.items():
            row=[op.consume(tick,x) for op,x in zip(ops,features,strict=True)]
            if row[0] is not None:
                self.traces[phase].append(torch.stack(row))
        return super().step(closure)

    def report(self):
        data={}
        for phase,rows in self.traces.items():
            v=torch.stack(rows)
            assert torch.isfinite(v).all() and (v>=0).all()
            data[str(phase)]=v.tolist()
        return data


def make(parameters,rule,plan):
    assert rule=="observe"
    return Observer(parameters)
