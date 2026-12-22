"""Use the existing compressor and proposal. Replace the persistent-matrix solve only."""
import math
from collections import defaultdict
import torch
from matrix_evidence.optimizer import ContinualMatrix, descent, soften
from .overlap import prepare,moments,solve_batch,reconstruct


class OverlapMatrix(ContinualMatrix):
    """The optimizer has the fixed A interface. Transient bases never enter checkpoints."""

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._plans={}
        self.last=[]
        if self.param_groups[0]['turn_degrees']:
            raise ValueError("the experiment does not combine post-solve rotations")

    def load_state_dict(self,state_dict):
        super().load_state_dict(state_dict)
        self._plans={}
        self.last=[]

    def finish_task(self):
        self._plans.clear()
        self.last=[]
        return super().finish_task()

    @staticmethod
    def _write(p,s,step,span):
        w=p.flatten(1)
        value=w+step
        sign=1.-2.*((s["count"]//span)%2)
        s["contrast"].add_((value-w)*sign)
        s["balance"].add_(sign)
        p.copy_(value.view_as(p))
        s["count"]+=1

    @torch.no_grad()
    def step(self,closure=None):
        if closure is not None:
            raise ValueError("provide a single accumulated gradient")
        cfg,=self.param_groups
        if not math.isfinite(cfg["lr"]) or cfg["lr"]<0.:
            raise ValueError("invalid learning rate")
        self.last=[]
        if not cfg['penalty'] or not any('left' in self.state[p] for p in cfg['params']):
            return super().step()
        if "_activation" not in cfg:
            self._prepare_group(cfg)
        pending=defaultdict(list)
        for p in cfg["params"]:
            if p.grad is None:
                continue
            if p.grad.layout!=torch.strided:
                raise TypeError("dense gradients required")
            s=self.state[p]
            if "count" not in s:
                self._prepare(p,s,cfg)
                if s.get("coeffs") is not None:
                    s["coeffs"]=()  # The per-task factorization is rebuilt when restoring.
            if p.ndim<2:
                factor=cfg["vector_factor"] if s.get("previous",False) else 1.
                p.add_(p.grad*s["scale"],alpha=-.6823278038280193*cfg["lr"]*factor)
                s["count"]+=1
                continue
            w,g=p.flatten(1),p.grad.flatten(1)
            beta=cfg["beta"]
            s["m"].lerp_(g,1.-beta)
            h=torch.lerp(g,s["m"],beta)
            radius=math.sqrt(g.numel())*cfg["rms"]*(cfg["lr"]/cfg["base"])
            proposal=-radius*s["scale"]*soften(h,cfg["iterations"])
            if s["coeffs"] is None:
                step,_=descent(proposal,g,None)
                if "total" in s:
                    step=self._incoming(w,g,step,s,cfg)
                self._write(p,s,step,cfg["span"])
                continue
            if p not in self._plans:
                self._plans[p]=prepare(s["left"],s["right"],cfg["penalty"],w)
            plan=self._plans[p]
            pending[p.device].append((p,s,proposal,g,plan,moments(proposal,g,plan)))
        for items in pending.values():
            alpha,nu,width=solve_batch([a[-1] for a in items])
            data=[]
            for i,(p,s,proposal,g,plan,stats) in enumerate(items):
                step=reconstruct(proposal,g,plan,alpha[i],nu[i])
                before=p.flatten(1)
                realized=(before+step)-before
                norm=proposal.norm()
                tiny=torch.finfo(p.dtype).tiny
                data.append(torch.stack((norm.square(),step.square().sum(),realized.square().sum(),
                    (realized*g).sum().clamp_min(0.)/(norm*g.norm()).clamp_min(tiny),
                    (realized-step).norm()/norm.clamp_min(tiny),width[i].to(p),
                    (step*g).sum().clamp_min(0.)/(norm*g.norm()).clamp_min(tiny),
                    (step.norm()-norm).clamp_min(0.)/norm.clamp_min(tiny))))
                self._write(p,s,step,cfg["span"])
            # Numerical diagnostic only. No parameter snapshots or task data.
            self.last.append(torch.stack(data))
