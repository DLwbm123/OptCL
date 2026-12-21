"""Control weakly identifiable matrix translations using the total gradient."""
import math
from pathlib import Path
import sys
import torch

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_split_v230.optimizer import SplitMetric, soften, descent


def insensitive(a,b,threshold):
    """a and b are exponentially weighted totals of row-sum and full energies."""
    return (threshold*b/(a+threshold*b).clamp_min(1.e-30)).square()


def compatible(y,w,g,ridge,common):
    """Second prox with a translation penalty and a descent half-space."""
    scale = 1./(1.+ridge)
    fraction = common/(1.+ridge+common)
    z = w+y
    p = y-scale*(ridge*z+fraction*z.mean(dim=0,keepdim=True))
    n = scale*(g-fraction*g.mean(dim=0,keepdim=True))
    violation = (g*p).sum().clamp_min(0.)
    dual = violation/(g*n).sum().clamp_min(1.e-30)
    return p-dual*n, dual


class SymmetryMetric(SplitMetric):
    """No classifier identifiers. All matrices use the same evidence rule."""
    extra = ("confidence_sum","strong","shrink_sum","common_sum","correction_sq",
             "initial_norm","initial_mean_mode","norm","mean_mode","translation_ratio")

    def __init__(self,params,lr=.1,*,ridge=.65,common=8.,window=.95,threshold=.002,**kwargs):
        if not (0<=window<1 and ridge>=0 and common>=0 and threshold>0
                and all(math.isfinite(t) for t in [window,ridge,common,threshold])):
            raise ValueError("invalid translation settings")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            assert cfg["guard"]
            cfg.update(ridge=ridge,common=common,window=window,threshold=threshold)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim>=2:
            s["mass"],s["combined"] = p.new_zeros(()),p.new_zeros(())
            s["extra"] = p.new_zeros(5)

    def _kernel(self,active):
        for p,cfg in active:
            if p.ndim<2:
                super()._kernel([(p,cfg)])
                continue
            s = self.state[p]
            g,w = p.grad.flatten(1),p.flatten(1)
            grad = g.square().sum()
            gamma = cfg["window"]
            s["mass"].lerp_(grad,1.-gamma)
            s["combined"].lerp_(g.sum(0).square().sum(),1.-gamma)
            confidence = insensitive(s["combined"],s["mass"],cfg["threshold"])
            beta = cfg["beta"]
            s["m"].lerp_(g,1.-beta)
            h = torch.lerp(g,s["m"],beta)
            radius = math.sqrt(g.numel())*cfg["rms"]*(cfg["lr"]/cfg["base"])
            proposal = -radius*s["scale"]*soften(h,cfg["iterations"])
            y,cost = descent(proposal,g,s["coeffs"])
            rate = confidence*(torch.linalg.vector_norm(y)/math.sqrt(g.size(0)))
            ridge = rate*cfg["ridge"]
            common = rate*cfg["common"]
            step,_ = compatible(y,w,g,ridge,common)
            value = w+step
            d = value-w
            work = -(d*g).sum()
            size = d.square().sum()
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
            s["extra"].add_(torch.stack([confidence,(confidence>.5).to(g),ridge,common,
                                         (d-y).square().sum()]))
            p.copy_(value.view_as(p))

    @torch.no_grad()
    def finish_task(self):
        records = []
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s = self.state.get(p,{})
                if "extra" not in s:
                    continue
                w = p.flatten(1)
                stats = [*s["extra"].unbind()]
                for x in (s["entry"],w):
                    stats.extend((torch.linalg.vector_norm(x),
                                  torch.linalg.vector_norm(x.mean(0))*math.sqrt(x.size(0))))
                stats.append(s["combined"]/s["mass"].clamp_min(1.e-30))
                records.append(torch.stack(stats))
        stats = super().finish_task()
        if records:
            values = torch.stack(records)
            if not torch.isfinite(values).all():
                raise ArithmeticError("invalid translation statistics")
            stats.update(translation_columns=list(self.extra),translation=values.tolist())
        return stats
