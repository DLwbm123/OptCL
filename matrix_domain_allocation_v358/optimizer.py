"""Native updates; intervene only on the statistics accumulated at task boundaries."""
import math

import torch

from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_split_v230.optimizer import merge

POLICIES = ("true", "none", "endpoint", "trace", "sorted")


def assign(rule, original, endpoint):
    # eigh lists the endpoint directions in increasing order of singular value.
    if rule == "sorted":
        return tuple(x.sort().values for x in original)
    if rule == "trace":
        scale = endpoint / endpoint.sum().clamp_min(1.e-30)
        return tuple(scale * x.sum() for x in original)
    if rule == "true":
        return original
    if rule == "endpoint":
        return endpoint, endpoint
    if rule == "none":
        return tuple(torch.zeros_like(endpoint) for _ in range(2))
    raise ValueError(rule)


def allocate(d, r, rank, previous, rule, atol):
    """Return factors and diagnostics, all evaluated on this trajectory's own displacement."""
    k = min(rank, max(1, min(d.shape)//4))
    x = d.double()
    reverse = x.size(0) > x.size(1)
    y = x.T if reverse else x
    values, vectors = torch.linalg.eigh(y @ y.T)
    u, e = vectors[:, -k:], values[-k:].clamp_min(0.)
    v = (y.T @ u) / e.sqrt().clamp_min(1.e-30)
    valid = e > e.max()*1.e-12
    energy = x.square().sum()
    endpoint = (e / energy.clamp_min(1.e-30)) * valid
    base = None
    if rule in ("none", "endpoint"):
        assert r is None
    else:
        z = r.double()
        h = z.T if reverse else z
        denom = (energy + z.square().sum()).clamp_min(1.e-30)
        left = ((e - (h.T @ u).square().sum(dim=0)).clamp_min(0.) / denom) * valid
        right = ((e - (h @ v).square().sum(dim=0)).clamp_min(0.) / denom) * valid
        base = (right, left) if reverse else (left, right)
    a, b = assign(rule, base, endpoint)
    basis = (v,u) if reverse else (u,v)
    diag = dict(rows=d.size(0), cols=d.size(1), singular=values.clamp_min(0.).sqrt().tolist(),
                energy=float(energy), endpoint=endpoint.tolist(), left=a.tolist(), right=b.tolist())
    if base is not None:
        before, after = torch.stack(base), torch.stack((a,b))
        trace_error = (before.sum(1)-after.sum(1)).abs().max()
        ordered = before.sort(dim=1).values
        spectrum_error = (ordered-after.sort(dim=1).values).abs().max()
        diag.update(original_left=base[0].tolist(), original_right=base[1].tolist(),
                    trace_error=float(trace_error), spectrum_error=float(spectrum_error),
                    reorder_l1=float((ordered-before).abs().sum()),
                    change_l1=float((after-before).abs().sum()),
                    reference_mass=float(before.sum()))
        if diag["trace_error"] > atol or (rule != "trace" and diag["spectrum_error"] > atol):
            raise ArithmeticError("new-history invariant")
    if rule == "none":
        return {}, diag
    factors = [merge(old, direction*w.sqrt(), k)
               for old,direction,w in zip(previous,basis,(a,b),strict=True)]
    if not all(torch.isfinite(f).all() for f in factors):
        raise ArithmeticError("nonfinite factors")
    diag["carried"] = [float(f.square().sum()) for f in factors]
    diag["carried_spectrum"] = [f.double().square().sum(0).tolist() for f in factors]
    # Preserve the original GPU reduction order in the scalar history as well.
    diag["increment"] = .5*(float(a.sum())+float(b.sum()))
    if not 0. <= diag["increment"] <= 1.00001:
        raise ArithmeticError("invalid history mass")
    return dict(left=factors[0],right=factors[1]), diag


class AllocationMetric(AdaptiveMetric):
    """Use the v265 first-domain reference, proposal, halfspace and matrix solver unchanged."""
    def __init__(self, params, *, rule, atol, **kwargs):
        if rule not in POLICIES:
            raise ValueError(rule)
        self.rule = rule
        self.atol = atol
        self.alternating = rule not in ("none", "endpoint")
        if rule == "none":
            kwargs.update(penalty=0., coefficient=0.)
        super().__init__(params, **kwargs)
        assert len(self.param_groups) == 1 and self.param_groups[0]["guard"]

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim >= 2 and not self.alternating:
            # No contrast accumulator and no sign arithmetic on these two paths.
            del s["contrast"], s["balance"]

    def _kernel(self,active):
        if self.alternating:
            return super()._kernel(active)
        # Same native v240 arithmetic, omitting the two contrast accumulations.
        for p,cfg in active:
            if p.ndim < 2:
                super()._kernel([(p,cfg)])
                continue
            g,w = p.grad.flatten(1),p.flatten(1)
            s = self.state[p]
            beta = cfg["beta"]
            s["m"].lerp_(g,1.-beta)
            h = torch.lerp(g,s["m"],beta)
            radius = math.sqrt(g.numel())*cfg["rms"]*(cfg["lr"]/cfg["base"])
            proposal,step,cost = self._local(w,g,h,radius,s,cfg)
            value = w+step
            d = value-w
            work = -(d*g).sum()
            size, grad = d.square().sum(),g.square().sum()
            uphill = (-work).clamp_min(0.)/(size*grad).sqrt().clamp_min(1.e-30)
            one = torch.ones_like(work)
            s["audit"].add_(torch.stack([one,one*int("left" in s),proposal.square().sum(),size,
                (proposal-d).square().sum(),work,(work<0.).to(g),cost,uphill,
                (cost>0.).to(g),s["scale"],grad,one*radius**2,-(proposal*g).sum()]))
            p.copy_(value.view_as(p))

    @torch.no_grad()
    def finish_task(self):
        self.invalidate()
        cfg, = self.param_groups
        stats, steps, blocks, dual = [], [], [], []
        # Payload of state tensors. Excludes parameters, gradients and Python scalars.
        def size(x):
            if isinstance(x,torch.Tensor):
                return x.nbytes
            if isinstance(x,(tuple,list)):
                return sum(map(size,x))
            if isinstance(x,dict):
                return sum(map(size,x.values()))
            return 0
        working = sum(size(self.state[p]) for p in cfg["params"])
        for p in cfg["params"]:
            s = self.state[p]
            if "audit" not in s:
                continue
            line = s["audit"].double().cpu()
            if not torch.isfinite(line).all() or not torch.isfinite(p).all():
                raise ArithmeticError("nonfinite state")
            steps.append(int(line[0]))
            keep = dict(previous=True,score=s["score"])
            if p.ndim >= 2:
                d = p.flatten(1)-s["entry"]
                r = (s["contrast"]-(s["balance"]/steps[-1])*d) if self.alternating else None
                new, diag = allocate(d,r,cfg["rank"],(s.get("left"),s.get("right")),self.rule,self.atol)
                diag.update(score=float(s["score"]),scale=float(s["scale"]))
                keep.update(new)
                if new:
                    # Same pre-merge cumulative statistic as v257.
                    keep["cumulative"] = s.get("cumulative",0.) + diag["increment"]
                if "dual" in s:
                    dual.append(dict(index=len(blocks), stats=s["dual"].tolist(),
                                     exposure=s["exposure"], response=s["response"].tolist()))
                stats.append(line)
                blocks.append(diag)
            self.state[p] = keep
        totals = dict(zip(self.columns,torch.stack(stats).sum(0).tolist(),strict=True))
        return dict(totals=totals, blocks=len(blocks), allocation=blocks, dual=dual,
                    steps=max(steps), min_steps=min(steps), context=cfg.pop("context",None),
                    working_bytes=working, history_bytes=sum(size(self.state[p]) for p in cfg["params"]))
