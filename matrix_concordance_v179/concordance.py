"""Statistics of consecutive matrix gradients and the symmetric lag predictor."""
import torch


def tr(x):
    return x.transpose(-2, -1)


def sq(x):
    return x.square().sum((-2, -1), keepdim=True)


def unit(x):
    return x / sq(x).sqrt().clamp_min(1e-20)


def record(c, p, previous, valid, current):
    """C=mean of marginal second moments, P=mean of symmetrized cross moments."""
    a = unit(current)
    b = previous
    c.add_(0.5 * ((a @ tr(a)) * valid + b @ tr(b)))
    x = a @ tr(b)
    p.add_(0.5 * (x + tr(x)))
    b.copy_(a)


def solve(c, p):
    """Solve RX + XR = 2P, R = C + I/m. Return B = I + X."""
    m = c.shape[-1]
    eye = torch.eye(m, dtype=c.dtype, device=c.device)
    s, q = torch.linalg.eigh(0.5 * (c + tr(c)))
    s = s + 1. / m
    y = (tr(q) @ (p + tr(p)) @ q) / (s.unsqueeze(-2) + s.unsqueeze(-1))
    x = q @ y @ tr(q)
    return eye + 0.5 * (x + tr(x))


def propose(g, b, metric, radius):
    """Return the physical step and its ratio to the unmodulated radius."""
    h = b @ g
    y = unit(metric(h) @ h)
    d = b @ y
    return -radius * d, sq(d).sqrt()
