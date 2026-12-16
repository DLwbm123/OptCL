"""A single isotropic prior under a total historical response constraint."""
import torch
from exposure import fit, transform


def pool(moment, previous, bound):
    assert 0 < bound < 1.
    trace = moment.trace()
    assert torch.isfinite(trace) and trace > 0
    current = moment/trace
    summed = current if previous is None else previous + current
    return summed, dict(d=moment.size(0), energy=float(trace), mass=float(summed.trace()))


def factor(summed, age, budget):
    assert abs(float(summed.trace())-age) < 1e-4
    b, stats = fit(summed, None, budget/float(summed.trace()))
    stats["total_response"] = stats["after"]*float(summed.trace())
    assert abs(stats["total_response"]-budget) < 3e-6
    return b, stats


def length_only(g, b, metric):
    z = transform(g, b, metric)
    if b is None:
        return z
    return transform(g, None, metric)*z.square().sum((-2, -1), keepdim=True).sqrt()
