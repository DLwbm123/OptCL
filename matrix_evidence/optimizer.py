"""Continual matrix updates for dense, total gradients. PyTorch is the only dependency.

Defaults reproduce v244. Pass condition=True and coefficient=.5 for v265.
Add row_bound=True to constrain incoming reference rows as in v276.
For the v274 experiment use v265 with turn_degrees=30 on persistent parameters.
Use FP32 master parameters, optionally with autocast.
Call finish_task() at known boundaries. Keep fixed parameters in place or use
rebind() after finish_task() if the trainable parameter set changes.
"""
from collections import defaultdict
import math

import torch

__all__ = ["ContinualMatrix"]


def unit(x):
    return x / torch.linalg.vector_norm(x).clamp_min(1.e-20)


def soften(x, steps):
    """Smooth polar iteration on the shorter side, singular values in [0,1]."""
    t = x.size(0) > x.size(1)
    y = unit(x.T.contiguous() if t else x)
    for _ in range(steps):
        y = torch.addmm(y, y @ y.T, y, beta=1.5, alpha=-.5)
    return unit(y.T.contiguous() if t else y)


def merge(old, new, rank):
    """Truncate the PSD sum in factored form. Zero columns carry zero mass."""
    if old is not None:
        new = torch.cat((old.double(), new), dim=1)
    _, rot = torch.linalg.eigh(new.T @ new)
    return (new @ rot[:, -rank:]).float().contiguous()


def subspace(factor):
    length = torch.linalg.vector_norm(factor, dim=0)
    return torch.where(length > length.max()*1.e-5, factor / length.clamp_min(1.e-20), 0.)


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


def insensitive(a,b,threshold):
    """a and b are exponentially weighted totals of row-sum and full energies."""
    return (threshold*b/(a+threshold*b).clamp_min(1.e-30)).square()


def leader(a,e,radius,noise):
    norm = torch.linalg.vector_norm(a)
    threshold = noise*e.sqrt()
    factor = radius/torch.maximum(norm,threshold).clamp_min(1.e-20)
    return -a*factor,norm,threshold


def row_leader(z):
    """Centered, row-capped dual solution with a relative gap test.

    Return the original leader on a zero input or an unreliable solve.
    The certificate refers to the reference computed in FP64 before casting.
    """
    a = z.double()
    m = a.size(0)
    radius = a.norm() / math.sqrt(m)
    v = a / radius.clamp_min(1.e-25)
    offset = v.mean(0, keepdim=True)

    def project(t):
        return t / t.norm(dim=1, keepdim=True).clamp_min(1.)

    for _ in range(26):
        free = project((v-offset) / .5)
        offset = offset + .5 * free.mean(0, keepdim=True)
    free = project((v-offset) / .5)
    x = free - free.mean(0, keepdim=True)
    x = x / x.norm(dim=1).max().clamp_min(1.)
    upper = ((v-offset)*free).sum() - .25*free.square().sum()
    lower = (v*x).sum() - .25*x.square().sum()
    bound = (((upper-lower)/m).clamp_min(0.) + 1.e-12).mul(4.).sqrt()
    candidate = (x*radius).to(z)
    accept = (radius > 1.e-25) & (bound <= .005) & torch.isfinite(candidate).all()
    return torch.where(accept, candidate, z), accept, bound


def _gram_turn(w, g, d, degrees):
    """Rotate only the free part of d, retaining its norm and gradient work."""
    def normalize(x):
        return x / x.norm().clamp_min(1.e-25)

    def dot(x, y):
        return (x*y).sum()

    z = normalize(w-w.mean(0, keepdim=True))
    t = z @ (z.T @ z) if z.size(0) > z.size(1) else (z @ z.T) @ z
    h = t - dot(z, t)*z
    n, u = normalize(g), normalize(h)
    base = dot(d, n)*n
    x = d - base
    x = x - dot(x, n)*n
    radius = x.norm()
    e = normalize(x)
    normal = u - dot(u, n)*n
    a = dot(normal, e)
    v = normal - a*e
    v = v - dot(v, n)*n
    v = v - dot(v, e)*e
    b = v.norm()
    scale = (a.square()+b.square()).sqrt()
    offset = dot(base, u)
    phi = torch.atan2(b, a)
    target = (-offset/(radius*scale).clamp_min(1.e-30)).clamp(-1., 1.).acos()
    theta = (target-phi).clamp(0., math.radians(degrees))
    valid = (radius > 1.e-5*d.norm()) & (b > 1.e-5) & (h.norm() > 1.e-12)
    active = valid & (dot(d, u) > 0.) & (theta > 0.)
    candidate = base + radius*(theta.cos()*e-theta.sin()*normalize(v))
    return torch.where(active, candidate, d)


class ContinualMatrix(torch.optim.Optimizer):
    """A single parameter group with no hooks, replay inputs, or model metadata.

    Learning rates rescale the matrix radius relative to the base rate and
    scale the vector update absolutely. An unmodified optimizer can also be
    used over one stream. Only finish_task() forms cross-task memory.
    """

    def __init__(self, params, lr=.1, *, rms=.00035, beta=.85, iterations=4,
                 rank=8, penalty=128., vector_factor=.25, prior=80., span=32,
                 half=.125, window=.95, threshold=.002, size=.8, noise=2.5,
                 tracking=.2, condition=False, coefficient=0., row_bound=False,
                 turn_degrees=0.):
        options = dict(rms=rms, beta=beta, iterations=iterations, rank=rank,
                       penalty=penalty, vector_factor=vector_factor, prior=prior,
                       span=span, half=half, window=window, threshold=threshold,
                       size=size, noise=noise, tracking=tracking,
                       condition=condition, coefficient=coefficient, row_bound=row_bound,
                       turn_degrees=turn_degrees)
        if not (all(math.isfinite(v) for v in (lr, *options.values()))
                and all(type(v) is int for v in (rank, iterations, span))
                and min(lr, rms, half, size, noise, threshold, rank, span) > 0
                and isinstance(condition, bool) and isinstance(row_bound, bool)
                and 0. <= turn_degrees <= 90.
                and min(iterations, prior, vector_factor, penalty, coefficient) >= 0
                and 0 <= window < 1 and 0 <= beta < 1 and 0 < tracking <= 1):
            raise ValueError("invalid optimizer parameters")
        active = list(params)
        if not all(isinstance(p, torch.Tensor) and p.numel() > 0 and
                   p.layout == torch.strided and p.dtype in (torch.float32, torch.float64)
                   for p in active):
            raise TypeError("pass an iterable of nonempty dense FP32 or FP64 parameters")
        if len({id(p) for p in active}) != len(active):
            raise ValueError("a parameter appeared more than once")
        self._option_keys = tuple(options)
        super().__init__(active, dict(lr=lr, base=lr, **options))
        self._initialize()

    @torch.no_grad()
    def _initialize(self):
        cfg, = self.param_groups
        groups = defaultdict(list)
        for p in cfg["params"]:
            if p.ndim >= 2:
                groups[tuple(p.flatten(1).shape)].append(p)
        signals = []
        for rows in groups.values():
            scores = torch.stack([structure(p.flatten(1)).to(rows[0]) for p in rows])
            center = scores.median()
            for z, p in zip(scores, rows):
                z = z + (center-z).clamp_min(0.)
                signal = z / (cfg["half"] + z)
                self.state[p]["score"] = signal.to(p)
                signals.append(signal)
        for p in cfg["params"]:
            if p.ndim < 2:
                self.state[p]["score"] = (torch.stack([v.to(p) for v in signals]).median()
                                           if signals else p.new_zeros(()))

    def add_param_group(self, param_group):
        if self.param_groups:
            raise ValueError("use rebind(parameters) after finish_task() to change parameters")
        super().add_param_group(param_group)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # merge() stores the two compact factors in FP32 even for FP64 models.
        # The default loader casts them to the parameter dtype, changing the
        # normalization used when the following stage opens.
        for state in self.state.values():
            for key in ("left", "right"):
                if key in state:
                    state[key] = state[key].float()
        # Preserve the update rule of older saved configurations.
        for cfg in self.param_groups:
            cfg.setdefault("condition", False)
            cfg.setdefault("coefficient", 0.)
            cfg.setdefault("row_bound", False)
            cfg.setdefault("turn_degrees", 0.)

    def rebind(self, params):
        """Return an optimizer for a changed set, resetting the schedule to the base rate.

        Parameters retained by identity carry compact history. New objects are
        initialized from their values. The caller owns any freezing or slicing.
        """
        if any("count" in s for s in self.state.values()):
            raise RuntimeError("finish the current task before changing the parameter set")
        cfg, = self.param_groups
        options = {k: cfg[k] for k in self._option_keys}
        new = type(self)(params, lr=cfg["base"], **options)
        for p in new.param_groups[0]["params"]:
            if p in self.state and self.state[p].get("previous", False):
                new.state[p] = self.state[p].copy()
        return new

    def _prepare_group(self, cfg):
        """Aggregate the restored prior only once, before this stage's first step."""
        cfg["_activation"] = 1.
        cfg["_pressure"] = 0.
        if not (cfg["condition"] or cfg["coefficient"]):
            return
        matrices = [self.state[p] for p in cfg["params"] if p.ndim >= 2]
        if not matrices:
            return
        if cfg["condition"]:
            ref = matrices[0]["score"]
            center = torch.stack([s["score"].to(ref) for s in matrices]).median()
            cfg["_activation"] = float((cfg["prior"] * center).clamp(0., 1.))
        if cfg["_activation"] and cfg["coefficient"]:
            numer = denom = 0.
            for s in matrices:
                odds = cfg["prior"] * float(s["score"])
                weight = odds / (1. + odds)
                numer += weight * s.get("cumulative", 0.)
                denom += weight
            if denom:
                cfg["_pressure"] = cfg["coefficient"] * (numer / denom)

    @staticmethod
    def _prepare(p, s, cfg):
        s["scale"] = (1. + cfg["prior"] * s["score"]).reciprocal()
        s["count"] = 0
        if p.ndim < 2:
            return
        w = p.flatten(1)
        s.update(entry=w.clone(), m=torch.zeros_like(w), contrast=torch.zeros_like(w),
                 balance=w.new_zeros(()), coeffs=None)
        if "left" in s and cfg["penalty"] > 0.:
            s["coeffs"] = factors(s["left"], s["right"], cfg["penalty"], w)
        if (cfg["turn_degrees"] and w.size(0) >= 3 and w.size(1) >= 2
                and "previous" not in s and float(s["scale"]) > .5):
            s["measure"] = p.new_zeros(2)
        if cfg["_activation"] and p.size(0) > 1 and "previous" not in s and float(s["scale"]) > .5:
            s.update(total=torch.zeros_like(w), energy=p.new_zeros(()),
                     combined=p.new_zeros(()), mass=p.new_zeros(()))

    @staticmethod
    def _incoming(w, g, step, s, cfg):
        gamma = 1. - cfg["window"]
        s["combined"].lerp_(g.sum(0).square().sum(), gamma)
        s["mass"].lerp_(g.square().sum(), gamma)
        q = insensitive(s["combined"], s["mass"], cfg["threshold"])
        gate = cfg["_activation"] * q * (2. * s["scale"] - 1.).square()
        d = g - g.mean(0, keepdim=True)
        s["total"].add_(d)
        s["energy"].add_(d.square().sum())
        noise = cfg["noise"]
        if cfg["_pressure"] > 0.:
            r = s["total"].norm().square() / s["energy"].clamp_min(1.e-30)
            noise = noise / (1. + cfg["_pressure"] / (1. + r)).sqrt()
        z, _, _ = leader(s["total"], s["energy"], cfg["size"] * math.sqrt(g.size(0)), noise)
        if cfg["row_bound"]:
            z, _, _ = row_leader(z)
        rate = min(1., cfg["tracking"] * cfg["lr"] / cfg["base"])
        step, _ = descent(torch.lerp(step, rate * (z-w), gate), g, None)
        return step

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("accumulate the total gradient before step()")
        cfg, = self.param_groups
        if not math.isfinite(cfg["lr"]) or cfg["lr"] < 0.:
            raise ValueError("invalid learning rate")
        if "_activation" not in cfg:
            self._prepare_group(cfg)
        for p in cfg["params"]:
            if p.grad is None:
                continue
            if p.grad.layout != torch.strided:
                raise TypeError("dense gradients required")
            s = self.state[p]
            if "count" not in s:
                self._prepare(p, s, cfg)
            if p.ndim < 2:
                factor = cfg["vector_factor"] if s.get("previous", False) else 1.
                p.add_(p.grad * s["scale"], alpha=-.6823278038280193 * cfg["lr"] * factor)
            else:
                w, g = p.flatten(1), p.grad.flatten(1)
                beta = cfg["beta"]
                s["m"].lerp_(g, 1. - beta)
                h = torch.lerp(g, s["m"], beta)
                radius = math.sqrt(g.numel()) * cfg["rms"] * (cfg["lr"] / cfg["base"])
                proposal = -radius * s["scale"] * soften(h, cfg["iterations"])
                step, _ = descent(proposal, g, s["coeffs"])
                if "total" in s:
                    step = self._incoming(w, g, step, s, cfg)
                if "measure" in s:
                    s["measure"].add_(torch.stack([g.sum(0).square().sum(), g.square().sum()]))
                if cfg["turn_degrees"] and s.get("symmetric", False):
                    step = _gram_turn(w, g, step, cfg["turn_degrees"])
                value = w + step
                sign = 1. - 2. * ((s["count"] // cfg["span"]) % 2)
                s["contrast"].add_((value-w) * sign)
                s["balance"].add_(sign)
                p.copy_(value.view_as(p))
            s["count"] += 1

    @torch.no_grad()
    def finish_task(self):
        """Compress the realized trajectory and release all per-task accumulators."""
        cfg, = self.param_groups
        used = 0
        for p in cfg["params"]:
            s = self.state[p]
            if "count" not in s:
                continue
            if not torch.isfinite(p).all():
                raise ArithmeticError("nonfinite parameter")
            keep = dict(previous=True, score=s["score"])
            if p.ndim >= 2:
                d = p.flatten(1) - s["entry"]
                r = s["contrast"] - (s["balance"] / s["count"]) * d
                a, b, stats = sketch(d, r, cfg["rank"], (s.get("left"), s.get("right")))
                keep.update(left=a, right=b)
                if "measure" in s:
                    common, total = s["measure"].tolist()
                    if total > 0. and common <= cfg["threshold"] * total:
                        keep["symmetric"] = True
                elif s.get("symmetric", False):
                    keep["symmetric"] = True
                if cfg["coefficient"]:
                    mass = .5 * (float(stats[0]) + float(stats[1]))
                    keep["cumulative"] = s.get("cumulative", 0.) + mass
            self.state[p] = keep
            used += 1
        if not used:
            raise ValueError("no updates since the previous boundary")
        cfg.pop("_activation", None)
        cfg.pop("_pressure", None)
        return sum(x.nbytes for s in self.state.values() for x in s.values()
                   if isinstance(x, torch.Tensor))
