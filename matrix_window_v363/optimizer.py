"""Joint compression of a right-side metric and its projected targets."""
import math
import torch
from matrix_retained_v362.optimizer import Retained
from matrix_continuous_v361.optimizer import Continuous


def merge(q, t, e, v, wv, weight):
    """Return a common top-k approximation to S=UU' and Y=CU'.

    U contains old and incoming directions scaled by sqrt(evidence);
    C carries their corresponding target responses with the same scaling.
    """
    factors = (e.clamp_min(0).sqrt()[:, None], weight.clamp_min(0).sqrt()[:, None])
    def join(left, right):
        return torch.cat([left.double()*factors[0], right.double()*factors[1]], dim=-1)
    u = join(q, v)
    c = join(t, wv)
    values, rotation = torch.linalg.eigh(u.mT @ u)
    k = e.size(-1)
    values = values[:, -k:].flip(-1).clamp_min(0)
    valid = values > values[:, :1]*1e-6
    values = values*valid
    inv = valid / values.clamp_min(1e-60).sqrt()
    transform = rotation[:, :, -k:].flip(-1)*inv[:, None]
    return u @ transform, c @ transform, values


class Evidence(Retained):
    def __init__(self, params, *, mode, **cfg):
        assert mode in ("info", "reset", "fresh")
        super().__init__(params, rule="all", **cfg)
        self.mode = mode
        self.previous_samples = 0
        for params in self.groups.values():
            for p in params:
                s = self.state[p]
                s["evidence"] = torch.zeros_like(s["level"])

    def _refresh(self):
        local = self.mode == "fresh"
        observations = self.samples - self.previous_samples if local else self.samples
        assert observations > 0
        logs = []
        for params in self.groups.values():
            states = [self.state[p] for p in params]

            def pack(name):
                return torch.stack([s[name] for s in states])

            # Frozen at entry, not the weights or the sketch at exit.
            old = pack("q")
            target = pack("target")
            if self.mode == "reset":
                target = target - pack("gap")  # W_entry Q_old
            level = pack("level")
            rel = level / level.amax(1, keepdim=True).clamp_min(1e-30)
            weight = (level if local else rel) * (rel > 1e-7)
            q, t, evidence = merge(old, target, pack("evidence"), pack("v"), pack("wv"), weight)
            q, t = q.float(), t.float()
            rho = evidence / evidence.amax(1, keepdim=True).clamp_min(1e-30)
            shrink = self.strength*rho/(1+self.strength*rho)
            w = torch.stack([p.flatten(1) for p in params])
            gap = t - w@q
            # Record the modes actually used, after merging and truncation.
            gram = q.mT @ q - torch.diag_embed((rho > 0).float())
            logs.append(torch.stack([(rho>0).sum(1), rho.sum(1), rho.amax(1),
                        gram.abs().amax((1,2)), (old.mT@q).square().sum((1,2)),
                        gap.square().sum((1,2))], -1))
            b = pack("sketch").double()
            eig, vec = torch.linalg.eigh(b @ b.mT)
            eig = eig.clamp_min(0)
            keep = eig > eig.amax(1, keepdim=True)*1e-7
            next_v = ((b.mT@vec)*(keep/eig.clamp_min(1e-60).sqrt())[:, None]).float()
            next_level = eig*keep/observations
            next_wv = w@next_v
            width = next_v.size(2)
            for j, s in enumerate(states):
                # The captured optimizer graph owns these fixed addresses.
                s["level"].zero_()[:width].copy_(next_level[j])
                s["v"].zero_()[:, :width].copy_(next_v[j])
                s["wv"].zero_()[:, :width].copy_(next_wv[j])
                s["evidence"].copy_(evidence[j])
                s["gap"].copy_(gap[j])
                s["q"].copy_(q[j])
                s["target"].copy_(t[j])
                s["reduction"].copy_(shrink[j])
                s["recent"].zero_()
                if local:
                    del s["sketch"]
        self.previous_samples = self.samples
        a = torch.cat(logs)
        row = torch.stack([a[:,0].sum(), a[:,1].sum(), a[:,2].max(), a[:,3].max(),
                           a[:,4].sum(), a[:,5].sum()]).tolist()
        if not all(map(math.isfinite,row)) or row[2] > 1.0001 or row[3] > 1e-3:
            raise ArithmeticError(("invalid merged basis", self.tick, row))
        self.stats.append(dict(tick=self.tick,rank=row[0],mass=row[1],top=row[2],
                               gram_error=row[3],overlap=row[4],gap_sq=row[5]))
        if self.tick == 2*self.interval:
            assert self.audit()["totals"]["correction_sq"] < 1e-10


def build(params, rule):
    cfg = dict(lr=.1, k=32, interval=20, every=10, rms=.00035,
               prior=80., vector_factor=.25, iterations=4, beta=.85)
    if rule == "none":
        return Continuous(params, rule=rule, **cfg)
    cfg["strength"] = .1 if rule.endswith("01") else 1.
    if rule in ("carry01","carry1"):
        return Retained(params, rule="carry", **cfg)
    mode = {"info1":"info", "info01":"info", "reset1":"reset", "fresh1":"fresh"}[rule]
    return Evidence(params, mode=mode, **cfg)
