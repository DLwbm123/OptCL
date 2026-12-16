"""Signed control of layer response using one polynomial and a scalar dual."""
import torch
from geometry import inner, tr


def constrained(g, w, w0, b, hb, eb, metric):
    """All tensors are stacks, g and w have shape (batch,m,n)."""
    h = g@b
    q = (w-w0)@hb
    if eb is not None:
        q = q+eb
    q = q/inner(q,q).sqrt().clamp_min(1e-20)
    flipped = h.size(-2) > h.size(-1)
    if flipped:
        h, q = tr(h), tr(q)
    a = metric(h)
    y, z = a@h, a@q
    overlap = inner(q,y)
    price = (-overlap).clamp_min(0)/inner(q,z).clamp_min(1e-20)
    d = y+price*z
    denom = torch.maximum(inner(y,y), inner(d,d)).sqrt().clamp_min(1e-20)
    u = d/denom
    # Log initial and final movement along the unit risk gradient, plus progress retained.
    frac = inner(h,u)/inner(h,y).clamp_min(1e-20)*inner(y,y).sqrt()
    stats = torch.cat([(price>0).float(), overlap/denom, inner(q,u), frac], -1)
    return (tr(u) if flipped else u)@tr(b), stats.reshape(-1,4)


def exit_statistics(w, w0, moment, previous):
    """Cumulative response change at the selected endpoint, including restoration."""
    delta = w.double()-w0.double()
    s = delta@moment.double()
    one = float((s*delta).sum())
    mixed = 0. if previous is None else float((previous.double()*delta).sum())
    derivative = s if previous is None else s+previous.double()
    return one, 2*mixed, derivative.float()


def squared_schedule(rates, steps, plan):
    segments = list(rates) + [(steps,0.)]
    assert steps > 0 and rates[0][0] == 0
    return sum((min(end,steps)-start)*(rate/plan["rate"]*plan["target"])**2
               for (start,rate),(end,_) in zip(segments,segments[1:]) if start < steps)
