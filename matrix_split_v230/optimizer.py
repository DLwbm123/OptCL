"""A structured prior and split-trajectory metric for dense total gradients.

Only parameter values and the gradient supplied by the caller enter the update.
No examples, model names, class metadata, hidden activations or loss probes.
"""
import math
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matrix_stream_v229.optimizer import SpectralDrift, merge, soften, subspace, unit


@torch.no_grad()
def structure(w):
    """Positive evidence relative to two normalized Gaussian moments."""
    m, n = w.shape
    d = m*n
    y = unit(w.double())
    gram = y.T @ y if n < m else y @ y.T
    spectrum = (gram.square().sum()*((d+2)/(m+n+1)) - 1.).abs()
    tails = (d+2)*y.pow(4).sum() / 3. - 1.
    excess = (spectrum-4/math.sqrt(d)).clamp_min(0.) + (tails-4*math.sqrt(8/(3*d))).clamp_min(0.)
    return torch.where(gram.trace() > .5, excess, 0.).to(w)


@torch.no_grad()
def sketch(d, r, rank, previous=None, split=True):
    """Compare motion with the alternating-block contrast in each leading mode."""
    k = min(rank, max(1, min(d.shape)//4))
    x = d.double()
    contrast = r.double() if split else torch.zeros_like(x)
    reverse = x.size(0) > x.size(1)
    y, h = (x.T,contrast.T) if reverse else (x,contrast)
    values, vectors = torch.linalg.eigh(y @ y.T)
    u = vectors[:, -k:]
    e = values[-k:].clamp_min(0.)
    v = (y.T @ u) / e.sqrt().clamp_min(1.e-30)
    valid = (e > e.max()*1.e-12)
    denom = (x.square().sum()+contrast.square().sum()).clamp_min(1.e-30)
    left = ((e-(h.T @ u).square().sum(dim=0)).clamp_min(0.) / denom)*valid
    right = ((e-(h @ v).square().sum(dim=0)).clamp_min(0.) / denom)*valid
    a, b = u*left.sqrt(), v*right.sqrt()
    if reverse:
        a, b, left, right = b, a, right, left
    old_a, old_b = previous if previous is not None else (None,None)
    summary = torch.stack([left.sum(),right.sum(),e.sum()/denom,
                           (x.square().sum()-contrast.square().sum())/denom])
    return merge(old_a,a,k), merge(old_b,b,k), summary


def factors(a, b, weight, w):
    u, v = subspace(a).to(w), subspace(b).to(w)
    l, r = weight*a.to(w).square().sum(dim=0)[:,None], weight*b.to(w).square().sum(dim=0)[None,:]
    p = 1./(1.+l)-1.
    q = 1./(1.+r)-1.
    joint = 1./(1.+l+r)-1.-p-q
    return u, v, p, q, joint


def solve(x, coeffs):
    """Inverse of I + L(.) + (.)R, using two thin orthogonal factors."""
    if coeffs is None:
        return x
    u, v, p, q, joint = coeffs
    a, b = u.T @ x, x @ v
    return x + u @ (p*a) + (b*q + u @ (joint*(a @ v))) @ v.T


def descent(p, g, coeffs):
    """Minimize the metric objective subject to nonpositive gradient work."""
    y = solve(p, coeffs)
    normal = solve(g, coeffs)
    violation = (g*y).sum().clamp_min(0.)
    denom = (g*normal).sum().clamp_min(1.e-30)
    return y-normal*(violation/denom), violation


class SplitMetric(SpectralDrift):
    """A task boundary is optional. finish_task() merges compact matrix factors."""
    columns = ("count", "history", "proposed_sq", "motion_sq", "removed_sq", "work",
               "uphill", "pre_violation", "relative_uphill_sum", "active_correction",
               "scale_sum", "gradient_sq", "radius_sq", "proposed_work")

    @torch.no_grad()
    def __init__(self, params, lr=.1, *, rms=.00035, beta=.85, iterations=4,
                 rank=8, penalty=128., vector_factor=.25, prior=128., span=32,
                 split=True, guard=True):
        if not (math.isfinite(prior) and prior >= 0 and isinstance(span,int) and span>0
                and isinstance(rank,int) and isinstance(iterations,int)):
            raise ValueError("invalid structure or sketch setting")
        super().__init__(params, lr, rms=rms,beta=beta,iterations=iterations,rank=rank,
                         penalty=penalty,vector_factor=vector_factor)
        for cfg in self.param_groups:
            cfg.update(prior=prior,span=span,split=split,guard=guard)
            del cfg["diffusion"]
            values = []
            for p in cfg["params"]:
                if p.ndim >= 2:
                    z = structure(p.flatten(1)) if prior else p.new_zeros(())
                    self.state[p]["score"] = z
                    values.append(z)
            # Only the initial parameter ensemble informs the vector prior.
            for p in cfg["params"]:
                if p.ndim < 2:
                    self.state[p]["score"] = (torch.stack([z.to(p) for z in values]).median()
                                              if values else p.new_zeros(()))

    @torch.no_grad()
    def _prepare(self, p):
        if p.dtype not in (torch.float32, torch.float64):
            raise TypeError("use FP32 or FP64 master parameters")
        s = self.state[p]
        if "audit" in s:
            return
        s["audit"] = p.new_zeros(len(self.columns))
        cfg = next(c for c in self.param_groups if any(q is p for q in c["params"]))
        s["scale"] = (1.+cfg["prior"]*s["score"]).reciprocal()
        if p.ndim < 2:
            return
        w = p.flatten(1)
        s.update(entry=w.clone(),m=torch.zeros_like(w),contrast=torch.zeros_like(w),
                 balance=w.new_zeros(()),coeffs=None)
        if "left" in s and cfg["penalty"] > 0.:
            s["coeffs"] = factors(s["left"],s["right"],cfg["penalty"],w)

    def _kernel(self, active):
        for p,cfg in active:
            s = self.state[p]
            if p.ndim < 2:
                f = cfg["vector_factor"] if s.get("previous",False) else 1.
                p.add_(p.grad*s["scale"],alpha=-.6823278038280193*cfg["lr"]*f)
                s["audit"][0].add_(1.)
                continue
            g, w = p.grad.flatten(1), p.flatten(1)
            beta = cfg["beta"]
            s["m"].lerp_(g, 1.-beta)
            h = torch.lerp(g,s["m"],beta)
            radius = math.sqrt(g.numel())*cfg["rms"]*(cfg["lr"]/cfg["base"])
            proposal = -radius*s["scale"]*soften(h,cfg["iterations"])
            if cfg["guard"]:
                step, cost = descent(proposal,g,s["coeffs"])
            else:
                step = solve(proposal,s["coeffs"])
                cost = (step*g).sum().clamp_min(0.)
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
            p.copy_(value.view_as(p))

    @torch.no_grad()
    def finish_task(self):
        self.invalidate()
        stats, sizes, steps, vectors = [], 0, [], []
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s = self.state.get(p,{})
                if "audit" not in s:
                    continue
                line = s["audit"].double().cpu()
                if not torch.isfinite(line).all() or not torch.isfinite(p).all():
                    raise ArithmeticError("nonfinite update")
                steps.append(int(line[0]))
                keep = dict(previous=True,score=s["score"])
                sizes += s["score"].nbytes
                if p.ndim >= 2:
                    d = p.flatten(1)-s["entry"]
                    contrast = s["contrast"]-(s["balance"]/line[0].item())*d
                    left,right,q = sketch(d,contrast,cfg["rank"],
                                          (s.get("left"),s.get("right")),cfg["split"])
                    keep.update(left=left,right=right)
                    sizes += left.nbytes+right.nbytes
                    stats.append(line)
                    vectors.append([*map(int,d.shape),float(s["score"]),float(s["scale"]),
                                    *q.tolist(),float(left.square().sum()),float(right.square().sum())])
                self.state[p] = keep
        if not steps:
            raise ValueError("no updates")
        total = torch.stack(stats).sum(0) if stats else torch.zeros(len(self.columns))
        return dict(blocks=len(stats),steps=max(steps),min_steps=min(steps),history_bytes=sizes,
                    totals=dict(zip(self.columns,total.tolist(),strict=True)),prior_stats=vectors,
                    prior_columns=["rows","cols","score","scale","left","right","raw",
                                   "agreement","carried_left","carried_right"])
