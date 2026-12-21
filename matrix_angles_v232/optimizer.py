"""A row-sphere trust region with right-side activity and split-motion history."""
import math
from pathlib import Path
import sys

import torch

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_split_v230.optimizer import SplitMetric,subspace,soften


def dot(x,y):
    return (x*y).sum(-1,keepdim=True)


def rowlength(x):
    return torch.linalg.vector_norm(x,dim=-1,keepdim=True)


def right_inverse(x,coeffs):
    if coeffs is None:
        return x
    v,f = coeffs
    return x+((x@v)*f)@v.T


def tangent_step(p,w,coeffs,cap,sphere):
    """Project a vector into the tangent plane, then onto a metric ball."""
    y = right_inverse(p,coeffs)
    z = right_inverse(w,coeffs)
    multiplier = torch.where(sphere,dot(w,y)/dot(w,z).clamp_min(1.e-24),0.)
    u = y - z*multiplier
    nr = dot(p,u).clamp_min(0.).sqrt()
    length = torch.clamp(cap/nr.clamp_min(1.e-15),max=1.)
    return length*u, length, nr


def radii(w):
    raw = rowlength(w)
    nonzero = raw > 1.e-10
    avg = raw.square().mean().sqrt()
    alternative = torch.where(avg>1.e-10,avg,1.)
    return torch.where(nonzero,raw,alternative), nonzero & (w.size(1)>1)


def retract(w,d,radius,sphere):
    """Use a relative radius ball for initially zero rows and one-column matrices."""
    new = w+d
    gain = radius/rowlength(new).clamp_min(1.e-30)
    return new * torch.where(sphere,gain,gain.clamp_max(1.))


class AngleMetric(SplitMetric):
    columns = ("count","history","proposed_sq","motion_sq","removed_sq","work",
               "uphill","relative_uphill_sum","active_rows","rows","scale_sum",
               "gradient_sq","radius_sq","proposed_work","length_sum","envelope_sum",
               "angle_sq","radius_error_sum","tangent_error_sum")

    def __init__(self,params,lr=.1,*,angle=.02,beta=.85,iterations=4,rank=8,penalty=64.,
                 vector_factor=.25,prior=128.,span=32,split=True,cap=2.,
                 ema=.985,exponent=.25):
        if not (0. <= ema < 1. and cap>0 and angle>0 and exponent>=0
                and all(math.isfinite(v) for v in [angle,cap,ema,exponent])):
            raise ValueError("invalid angular trust region")
        super().__init__(params,lr,rms=angle,beta=beta,iterations=iterations,rank=rank,
                         penalty=penalty,vector_factor=vector_factor,prior=prior,span=span,
                         split=split,guard=False)
        for cfg in self.param_groups:
            cfg.update(angle=angle,cap=cap,ema=ema,exponent=exponent)
            del cfg["rms"],cfg["guard"]

    def load_state_dict(self,state_dict):
        super().load_state_dict(state_dict)
        for s in self.state.values():
            if "sphere" in s:
                s["sphere"] = s["sphere"].bool()

    @torch.no_grad()
    def _prepare(self,p):
        if "audit" in self.state[p]:
            return
        super()._prepare(p)
        if p.ndim<2:
            return
        s = self.state[p]
        cfg = next(c for c in self.param_groups if any(q is p for q in c["params"]))
        s["radius"],s["sphere"] = radii(s["entry"])
        s["var"],s["mass"],s["peak"] = (p.new_zeros(()) for _ in range(3))
        del s["coeffs"]
        s["right_inv"] = None
        s["row_cap"] = p.new_full((p.size(0),1),cfg["cap"])
        if "left" in s and cfg["penalty"]>0.:
            r = cfg["penalty"]*s["right"].to(p).square().sum(dim=0)
            s["right_inv"] = (subspace(s["right"]).to(p),-r/(1.+r))
            s["row_cap"].div_((1.+cfg["penalty"]*s["left"].to(p).square().sum(dim=1,keepdim=True)).sqrt())

    def _kernel(self,active):
        for p,cfg in active:
            s = self.state[p]
            if p.ndim<2:
                f = cfg["vector_factor"] if s.get("previous",False) else 1.
                p.add_(p.grad*s["scale"],alpha=-.6823278038280193*cfg["lr"]*f)
                s["audit"][0].add_(1.)
                continue
            g,w = p.grad.flatten(1),p.flatten(1)
            r,sphere = s["radius"],s["sphere"]
            grad = g*r
            beta = cfg["beta"]
            s["m"].lerp_(grad,1.-beta)
            h = torch.lerp(grad,s["m"],beta)
            value = grad.square().sum()
            ema = cfg["ema"]
            s["var"].lerp_(value,1.-ema)
            s["mass"].mul_(ema).add_(1.-ema)
            moment = s["var"]/s["mass"]
            s["peak"].copy_(torch.maximum(s["peak"],moment))
            fraction = (moment/s["peak"].clamp_min(1.e-30)).clamp(0.,1.)
            envelope = fraction.pow(cfg["exponent"])
            rate = cfg["angle"]*(cfg["lr"]/cfg["base"])*s["scale"]*envelope
            proposal = -math.sqrt(g.shape[0])*soften(h,cfg["iterations"])
            x,length,_ = tangent_step(proposal,w,s["right_inv"],s["row_cap"],sphere)
            proposed = r*rate*proposal
            jump = r*rate*x
            target = retract(w,jump,r,sphere)
            # A zero step should not quantize a stationary tensor again.
            target = torch.where((dot(jump,jump)>0.),target,w)
            d = target-w
            count = s["audit"][0]
            sign = 1.-2.*torch.floor(count/cfg["span"]).remainder(2.)
            s["balance"].add_(sign)
            s["contrast"].add_(d*sign)
            work = -(d*g).sum()
            size = d.square().sum()
            gn = g.square().sum()
            uphill = (-work).clamp_min(0.)/(size*gn).sqrt().clamp_min(1.e-30)
            radius_err = torch.where(sphere,(rowlength(target)/r-1.).abs(),0.).max()
            orth_err = torch.where(sphere,dot(w,x).abs()/r,0.).max()
            one = torch.ones_like(work)
            line = torch.stack([one,one*int("left" in s),proposed.square().sum(),size,
                                (proposed-d).square().sum(),work,(work<0).to(g),uphill,
                                (length<1.).to(g).sum(),one*g.shape[0],s["scale"],gn,
                                rate.square(),-(proposed*g).sum(),length.sum(),envelope,
                                rate.square()*x.square().sum(),radius_err,orth_err])
            s["audit"].add_(line)
            p.copy_(target.view_as(p))
