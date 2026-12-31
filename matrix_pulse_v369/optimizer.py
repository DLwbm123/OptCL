"""Scale a delayed matrix response correction by agreement of two causal statistics."""
import torch
from matrix_probe_v364.optimizer import WindowStep
from matrix_validation_v365.controls import ResetStep
from matrix_shift_v367.observer import Change
from matrix_concurrence_v368.observer import features


class PulseStep(ResetStep):
    """A single clock, including detector and pending correction state, across all steps."""

    def __init__(self,params,lr=.1,*,mode="pulse",constant=0.,diagnostics=False):
        if mode not in ("pulse","late","flat","reset") or not 0<=constant<=1:
            raise ValueError("invalid control")
        super().__init__(params,lr=lr)
        self.param_groups[0].update(mode=mode,constant=constant)
        self.diagnostics=diagnostics

    def _prepare(self):
        super()._prepare()
        if not self.layout:
            raise ValueError("a dense matrix is required")
        first=self.layout[0][0][0]
        s=self.state[first]
        self.sensors=Change(),Change()
        if "timing" not in s:
            s["timing"]=dict(left=vars(self.sensors[0]),right=vars(self.sensors[1]),
                             gain=first.new_zeros(()),lag=first.new_zeros(4),
                             used=first.new_zeros(()))
        self.timing=s["timing"]
        # Bind the small accumulator dictionaries after loading an optimizer checkpoint.
        self.sensors[0].__dict__=self.timing["left"]
        self.sensors[1].__dict__=self.timing["right"]

    @torch.no_grad()
    def step(self,closure=None):
        if self.layout is None:
            self._prepare()
        cfg=self.param_groups[0]
        t=cfg["tick"]+1
        st=self.timing
        x,y=features(self.layout,self.state)
        a=self.sensors[0].consume(t,x)
        b=self.sensors[1].consume(t,y)
        if a is not None:
            z=torch.minimum(a,b)
            inc=(1.-2./z.clamp_min(1.e-12)).clamp_min(0.)
            st["gain"]=torch.maximum(.75*st["gain"],inc)
        save=[]
        if t>40 and t%5==0:
            gain=st["gain"]
            if cfg["mode"]=="flat":
                used=st["used"].new_full((),cfg["constant"])
            elif cfg["mode"]=="late":
                used=st["lag"][0]
            else:
                used=gain
            st["lag"]=torch.cat([st["lag"][1:],gain.reshape(1)])
            st["used"]=used.clone()
            if self.diagnostics:
                if "log" not in st:
                    st["log"]=[]
                st["log"].append(torch.stack([z,inc,gain,used]))
            for ps,_ in self.layout:
                s=self.state[ps[0]]
                save.append((s,s["reduction"]))
                s["reduction"]=s["reduction"]*used
        if cfg["mode"]=="reset":
            super().step(closure)
        else:
            WindowStep.step(self,closure)
        # A merge replaced the reductions at t divisible by 20.
        if t%20:
            for s,r in save:
                s["reduction"]=r

    def report(self):
        z=torch.stack(self.timing["log"])
        assert torch.isfinite(z).all() and z[:,0].min()>=0
        assert z[:,1:].min()>=0 and z[:,1:].max()<=1
        return dict(blocks=len(z),score=z[:,0].tolist(),raw=z[:,1].tolist(),used=z[:,3].tolist())


def make(parameters,rule,plan):
    return PulseStep(parameters,lr=plan["lr_matrix"],mode="reset" if rule=="pulse_reset" else rule,
                     constant=plan["constant"],diagnostics=True)
