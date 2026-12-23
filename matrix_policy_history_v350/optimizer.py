"""Constrain the finite-precision adaptive proposal, on the optimizer side only."""
import torch
if __package__:
    from matrix_evidence.optimizer import descent, factors, sketch
else:
    from lib.optimizer import descent, factors, sketch

POLICIES=("tuned","free","full","within","endpoint")
WINDOWS={"full":160,"within":32,"endpoint":0}
DIAG=("proposal_sq","actual_sq","change_sq","positive_before","positive_ideal","positive_after",
      "work_before","work_after","count","active","proj","work_scale","step_scale")


def matrix(t):
    return t if t.ndim==2 else t.flatten(1)


class HistoryAdam(torch.optim.Adam):
    """Persistent moments. Track interleaved displacement at two fixed scales."""
    def __init__(self,params,rule,stage,options,penalty=128.,rank=8):
        ps=list(params)
        assert rule in POLICIES
        super().__init__(ps,capturable=True,fused=True,**options)
        assert ps and all(p.is_cuda and p.dtype==torch.float32 for p in ps)
        self.rule=rule
        self.stage=stage
        self.penalty=penalty
        self.rank=rank
        self.mats=[p for p in ps if p.ndim>=2]
        if not self.mats:
            raise ValueError("at least one dense matrix or tensor weight is required")
        self.priors={}
        self.closed=False

    @torch.no_grad()
    def open(self,priors):
        assert not self.closed
        dev=self.mats[0].device
        self.tick=torch.zeros((),device=dev,dtype=torch.int64)
        self.diagnostics=torch.zeros(len(self.mats),len(DIAG),device=dev,dtype=torch.float64)
        self.speed={k:torch.zeros((),device=dev) for k in [32,160]}
        self.starting=[matrix(x).clone() for x in self.mats]
        self.acc={k:[torch.zeros_like(matrix(p)) for p in self.mats] for k in self.speed}
        self.priors=priors
        self.coeffs=[None for _ in self.mats]
        if self.stage and self.rule in WINDOWS:
            assert len(priors[self.rule])==len(self.mats)
            self.coeffs=[factors(a,b,self.penalty,p) for p,(a,b) in zip(self.mats,priors[self.rule],strict=True)]

    @torch.no_grad()
    def step(self,closure=None):
        assert closure is None and not self.closed
        old=[matrix(p).clone() for p in self.mats]
        super().step()
        signs={span:1.-2.*((self.tick//span)%2) for span in self.speed}
        for s,val in signs.items():
            self.speed[s].add_(val)
        records=[]
        for j,(p,w,geom) in enumerate(zip(self.mats,old,self.coeffs,strict=True)):
            g=matrix(p.grad)
            prop=matrix(p)-w
            gp=(g*prop).sum()
            if self.stage and self.rule!="tuned":
                ideal,violation=descent(prop,g,geom)
                p.copy_((w+ideal).reshape_as(p))
                delta=matrix(p)-w
            else:
                ideal=delta=prop
                violation=torch.zeros_like(gp)
            gi=(g*ideal).sum()
            ga=(g*delta).sum()
            for span,sgn in signs.items():
                self.acc[span][j].add_(delta*sgn)
            nr=prop.square().sum()
            nx=delta.square().sum()
            one=torch.ones_like(gp)
            records.append(torch.stack([nr,nx,(prop-delta).square().sum(),gp.clamp_min(0),
                gi.clamp_min(0),ga.clamp_min(0),-gp,-ga,one,one*float(geom is not None),
                (violation>0).float(),g.norm()*nr.sqrt(),nr.sqrt()]))
        self.diagnostics.add_(torch.stack(records).double())
        self.tick.add_(1)

    @torch.no_grad()
    def finish(self,nupdates):
        assert not self.closed and int(self.tick)==nupdates
        self.closed=True
        state={}
        evidence={}
        for name,win in WINDOWS.items():
            if self.stage and self.rule!=name:
                continue
            prev=self.priors.get(name)
            new=[]
            diag=[]
            for j,(p,w) in enumerate(zip(self.mats,self.starting,strict=True)):
                d=matrix(p)-w
                residual=self.acc[win][j]-self.speed[win]/self.tick*d if win else torch.zeros_like(d)
                a,b,stats=sketch(d,residual,self.rank,None if prev is None else prev[j],split=bool(win))
                assert torch.isfinite(stats).all() and torch.isfinite(a).all() and torch.isfinite(b).all()
                new.append((a,b))
                diag.append(stats.tolist()+[float(a.square().sum()),float(b.square().sum())])
            state[name]=new
            evidence[name]=diag
        assert torch.isfinite(self.diagnostics).all()
        info=[dict(zip(DIAG,v,strict=True)) for v in self.diagnostics.tolist()]
        if self.stage and self.rule!="tuned":
            for rec in info:
                assert rec["positive_ideal"] <= 1.e-5*rec["work_scale"]+1.e-12
                # Applying the step to rounded weights can change its measured norm.
                assert rec["actual_sq"] <= 1.001*rec["proposal_sq"]+1.e-10
        else:
            assert all(rec["change_sq"]==0 for rec in info)
        return state,dict(motion=info,history=evidence)
