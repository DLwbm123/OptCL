"""Limit the effect of discarded history on each matrix step.

The full-history reference in the bound sums the unmerged per-task factors
along this same trajectory. No previous data or full-history matrices are held.
"""
import math
from pathlib import Path
import sys
import torch

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_split_v230.optimizer import SplitMetric, sketch, factors, soften, solve


def innovation_error(old, recent, retained):
    """Spectral norm of the compressed update error via a signed thin QR core."""
    b = torch.cat([old,recent,retained],dim=1).double()
    r = torch.linalg.qr(b,mode="r").R
    k = retained.shape[1]
    core = r[:,:-k] @ r[:,:-k].T - r[:,-k:] @ r[:,-k:].T
    return torch.linalg.eigvalsh(core).abs().max().item()


def update_strength(nominal,uncertainty,budget):
    return min(nominal,budget/uncertainty) if uncertainty>0. else nominal


def constrained(p,g,coeffs,progress=0.):
    """Same half-space solve as the previous rule when progress is zero."""
    y = solve(p,coeffs)
    n = solve(g,coeffs)
    rhs = (-progress)*(-(g*p).sum()).clamp_min(0.) if progress else 0.
    violation = ((g*y).sum()-rhs).clamp_min(0.)
    dual = violation/(g*n).sum().clamp_min(1.e-30)
    return y-n*dual,violation,dual,rhs


def residual_bound(d,p,g,l,r,strength,uncertainty,dual,rhs):
    """A posteriori error bound, evaluated numerically for the rounded displacement."""
    slack = rhs-(g*d).sum()
    correction = ((-slack).clamp_min(0.)/g.square().sum().clamp_min(1.e-30))*g
    feasible = d-correction
    residual = feasible-p+dual*g
    if l is not None:
        residual = residual + strength*(l @ (l.T @ feasible)+(feasible @ r) @ r.T)
    stationarity = torch.linalg.vector_norm(residual)
    impact = (strength*uncertainty)*torch.linalg.vector_norm(feasible)
    coeff = stationarity+impact
    complementarity = dual*slack.clamp_min(0.)
    distance = torch.linalg.vector_norm(correction)
    bound = distance+.5*(coeff+(coeff.square()+4.*complementarity).sqrt())
    return torch.stack((bound,distance,stationarity,impact,complementarity.sqrt()))


class ErrorMetric(SplitMetric):
    """Shrink protection precisely when the accumulated sketch is uncertain."""
    bound_names = ("bound","feasibility","stationarity","uncertainty","complementarity")

    def __init__(self,params,lr=.1,*,budget=.5,progress=0.,**kwargs):
        if not (math.isfinite(budget) and budget>=0. and 0<=progress<=1):
            raise ValueError("invalid uncertainty or work budget")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            if not cfg["guard"]:
                raise ValueError("the half-space is part of the error analysis")
            cfg.update(budget=budget,progress=progress)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim<2:
            return
        cfg = next(c for c in self.param_groups if any(q is p for q in c["params"]))
        delta = sum(s.get("errors",(0.,0.)))
        weight = update_strength(cfg["penalty"],delta,cfg["budget"])
        s["weight"] = weight
        s["bounds"] = p.new_zeros(2,len(self.bound_names),dtype=torch.float64)
        if weight!=cfg["penalty"]:
            s["coeffs"] = factors(s["left"],s["right"],weight,p) if weight else None

    def _kernel(self,active):
        for p,cfg in active:
            s = self.state[p]
            if p.ndim<2:
                f = cfg["vector_factor"] if s.get("previous",False) else 1.
                p.add_(p.grad*s["scale"],alpha=-.6823278038280193*cfg["lr"]*f)
                s["audit"][0].add_(1.)
                continue
            g,w = p.grad.flatten(1),p.flatten(1)
            beta = cfg["beta"]
            s["m"].lerp_(g,1.-beta)
            h = torch.lerp(g,s["m"],beta)
            radius = math.sqrt(g.numel())*cfg["rms"]*(cfg["lr"]/cfg["base"])
            proposal = -radius*s["scale"]*soften(h,cfg["iterations"])
            step,cost,dual,rhs = constrained(proposal,g,s["coeffs"],cfg["progress"])
            value = w+step
            d = value-w
            work = -(d*g).sum()
            size = d.square().sum()
            grad = g.square().sum()
            uphill = (-work).clamp_min(0.)/(size*grad).sqrt().clamp_min(1.e-30)
            count = s["audit"][0]
            sign = 1.-2.*torch.floor(count/cfg["span"]).remainder(2.)
            s["contrast"].add_(d*sign)
            s["balance"].add_(sign)
            one = torch.ones_like(work)
            line = torch.stack([one,one*int("left" in s),proposal.square().sum(),size,
                                (proposal-d).square().sum(),work,(work<0.).to(g),cost,uphill,
                                (cost>0.).to(g),s["scale"],grad,one*radius**2,-(proposal*g).sum()])
            s["audit"].add_(line)
            delta = sum(s.get("errors",(0.,0.)))
            left,right = (s["left"].to(w),s["right"].to(w)) if "left" in s else (None,None)
            bounds = residual_bound(d,proposal,g,left,right,s["weight"],delta,dual,rhs)
            relative = bounds.double()/torch.linalg.vector_norm(proposal).double().clamp_min(1.e-20)
            s["bounds"][0].add_(relative)
            s["bounds"][1].copy_(torch.maximum(relative,s["bounds"][1]))
            p.copy_(value.view_as(p))

    @torch.no_grad()
    def finish_task(self):
        before = []
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s = self.state.get(p,{})
                if p.ndim<2 or "audit" not in s:
                    continue
                recent = None
                if "left" in s:
                    d = p.flatten(1)-s["entry"]
                    contrast = s["contrast"]-(s["balance"]/s["audit"][0].item())*d
                    recent = sketch(d,contrast,cfg["rank"],None,cfg["split"])[:2]
                before.append((p,s.get("left"),s.get("right"),s.get("errors",(0.,0.)),recent,
                               s["weight"],s["bounds"].cpu(),cfg["budget"]))
        stats = super().finish_task()
        rows, moments = [], []
        for p,left,right,errors,recent,weight,totals,budget in before:
            assert weight*sum(errors)<=budget+1.e-8
            a,b = self.state[p]["left"],self.state[p]["right"]
            step = (0.,0.) if recent is None else (innovation_error(left,recent[0],a),
                                                   innovation_error(right,recent[1],b))
            accumulated = tuple(c+d for c,d in zip(errors,step,strict=True))
            if not all(math.isfinite(v) for v in accumulated) or not torch.isfinite(totals).all():
                raise ArithmeticError("invalid error audit")
            self.state[p]["errors"] = accumulated
            rows.append([weight,*errors,*step])
            moments.append(totals)
        if moments:
            data = torch.stack(moments)
            values = data[:,0].sum(0)/stats["totals"]["count"]
            stats.update(means=dict(zip(self.bound_names,values.tolist(),strict=True)),
                         peaks=dict(zip(self.bound_names,data[:,1].amax(0).tolist(),strict=True)),
                         omitted=rows,omitted_columns=["weight","left_before","right_before","left_new","right_new"])
        stats["history_bytes"] += 16*len(before)
        return stats
