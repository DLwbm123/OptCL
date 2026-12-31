"""Gradient-only, common-scale invariant features and a joint five-step score."""
import torch
from matrix_probe_v364.optimizer import WindowStep
from matrix_shift_v367.observer import Change


def features(layout,state):
    logs,align=[],[]
    for ps,_ in layout:
        g=torch.stack([p.grad.flatten(1) for p in ps])
        m=state[ps[0]]["momentum"]
        n2=g.square().sum((1,2)).clamp_min(1.e-30)
        logs.append((n2/(g.size(1)*g.size(2))).log()*.5)
        den=n2.sqrt()*torch.linalg.vector_norm(m,dim=(1,2))
        align.append((g*m).sum((1,2))/den.clamp_min(1.e-30))
    f=torch.cat(logs)
    return f-f.mean(),torch.cat(align)


class Observer(WindowStep):
    def __init__(self,params):
        super().__init__(params,strength=0.)
        self.measure={phase:(Change(phase),Change(phase)) for phase in (0,2,4)}
        self.traces={phase:[] for phase in self.measure}

    @torch.no_grad()
    def step(self,closure=None):
        if self.layout is None:
            self._prepare()
        tick=self.param_groups[0]["tick"]+1
        a,b=features(self.layout,self.state)
        for phase,(f,h) in self.measure.items():
            v,w=f.consume(tick,a),h.consume(tick,b)
            if v is not None:
                self.traces[phase].append(torch.minimum(v,w))
        super().step(closure)

    def report(self):
        result={}
        for ph,lst in self.traces.items():
            z=torch.stack(lst)
            assert torch.isfinite(z).all() and (z>=0).all()
            result[str(ph)]=z.tolist()
        return result


def make(parameters,rule,plan):
    assert rule=="observe"
    return Observer(parameters)
