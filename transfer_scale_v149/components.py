"""Frozen one-sided choices on the response or the cumulative displacement."""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"transfer_balance_v148"), str(ROOT/"transfer_transport_v144")]
from planes import Axes
from transport import Planes, flat, response


def group_ce(z, teacher, old):
    """Old-support mass vs its complement, including every other vocabulary token."""
    inside = z.index_select(1, old).logsumexp(1)
    outside = z.index_fill(1, old, -torch.inf).logsumexp(1)
    if teacher.size(1) != z.size(1):
        assert teacher.size(1) == old.numel()
        return F.softplus(outside-inside).mean()
    prob = teacher.index_select(1, old).sum(1).clamp(0, 1)
    return (prob*F.softplus(outside-inside) + (1-prob)*F.softplus(inside-outside)).mean()


def norm(z):
    return float(z.double().norm())


def dot(u, v):
    return float((u.double()*v.double()).sum())


def cosine(u, v):
    return dot(u, v)/max(1.e-40, norm(u)*norm(v))


def candidates(params, w, base, j, ratio, grad, full, mass, index, cfg, seed):
    sides = index % 2 == 0
    geo = Planes(params, cfg["angle"])
    axes = Axes(params, j, sides)
    step, active, count = geo.change(j, grad*ratio, full, sides)
    space = axes.coordinates(step, cfg["angle"])
    step_norm = norm(ratio*step)
    step_back = ratio*axes.change(-space).float()
    del axes
    d = w - base
    plane = Axes(params, d, sides)
    shape = full-mass
    targets = dict(full=full, mass=mass, shape=shape)
    coords = {}
    for name, value in targets.items():
        update = geo.change(d, grad, value, sides)[0]
        coords[name] = plane.coordinates(update, cfg["angle"])
    size = {k:norm(v) for k,v in coords.items()}
    common = min(size.values())
    assert 0 < step_norm <= size["full"] and common > 0
    coords["cumulative"] = coords["full"]
    coords["matched"] = coords["full"]*(step_norm/size["full"])
    for name in targets:
        coords[name] = coords[name]*(common/size[name])
    gen = torch.Generator().manual_seed(cfg["seed_offset"] + seed*1000 + index)
    x = coords["full"]
    signs = (torch.randint(2, x.shape, generator=gen)*2-1).to(x)
    coords["random"] = signs*x.abs()
    changes, facts = {}, {}
    for name in cfg["arms"]:
        if name == "step":
            plus, minus = ratio*step, step_back
            target = step_norm
            exemplar = step
            number = int(active)
        else:
            q = coords[name]
            plus, minus = plane.change(q).float(), plane.change(-q).float()
            target = norm(q)
            exemplar = plus
            number = int((q != 0).sum())
        # Only actual FP32 weight pairs are passed to the readout.
        u, v = w+plus, w+minus
        assert torch.isfinite(u).all() and torch.isfinite(v).all()
        changes[name] = (u, v)
        facts[name] = dict(length=target, plus=norm(u-w), minus=norm(v-w), active=number,
                           linear=dot(grad, u-w), teacher=dot(full, exemplar),
                           mass=dot(mass, exemplar), shape=dot(shape, exemplar))
    assert facts["step"]["linear"]<=0 and facts["step"]["teacher"]<=0
    assert facts["cumulative"]["linear"]<=0 and facts["cumulative"]["teacher"]<=0
    return changes, dict(actions=facts, right=sides, planes=count,
                  natural_ratio=size["full"]/step_norm, shared_radius=common,
                  teacher_norm=norm(full), mass_norm=norm(mass), shape_norm=norm(shape),
                  mass_shape=cosine(mass, shape), full_mass=cosine(full,mass),
                  full_shape=cosine(full,shape), cumulative_norm=norm(d), innovation_norm=norm(j))


class Capture:
    def apply(self, before, proxy, index):
        self.full = flat(proxy)


def select(t, index, x, y, origin):
    """All inputs here come from the ordinary fitting stream or its boundary snapshot."""
    def slots(key):
        return flat([t.opt.state[p][key] for p in t.matrices])
    group = t.opt.param_groups[0]
    beta, beta2 = group["betas"]
    h = t.cfg["horizon"]
    passive = -beta*slots("exp_avg")*response(beta2*slots("exp_avg_sq"), group, index, h)[1]
    q = t.teacher(x, y)
    z, _ = t.predict(x, y)
    old = t.task.by_order[:15].sort().values if t.text else torch.arange(10, device=z.device)
    loss = group_ce(z.float(), q, old)
    mass = flat(torch.autograd.grad(loss, t.matrices))
    del z, q, loss
    t.engine = Capture()
    t.advance(index, x, y, turn=True)
    s, a = response(slots("exp_avg_sq"), group, index, h)
    proposal = -a*slots("exp_avg") - passive
    grad = flat([p.grad for p in t.matrices])
    chosen, info = candidates(t.matrices, flat(t.matrices), origin, proposal, s/a, grad,
                              t.engine.full, mass, index, t.cfg, t.seed)
    return flat(t.ps), chosen, info
