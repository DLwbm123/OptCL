"""Task-local optimizer correction. No inputs from earlier tasks are needed."""
import torch
from torch.nn import functional as F


def contrast(z):
    return z - z.mean(-1, keepdim=True)


def factor(x):
    mean = x.mean(0)
    h = x - mean
    gram = h.T @ h
    reg = (gram.trace()/len(gram)).clamp_min(1e-14)
    gram.diagonal().add_(reg)
    return mean, h, reg, gram


def transfer(x, z):
    """Ridge transfer for an affine head, with intercept left unpenalized."""
    mu, h, _, gram = factor(x.double())
    y = z.double()
    mean = y.mean(0)
    w = torch.linalg.solve(gram, h.T @ (y-mean))
    return w.float().T, (mean-mu @ w).float()


class ResponseStep:
    """Commit an optimizer proposal at an interval boundary.

    Instantiate once just after head expansion. The optimizer continues to
    own its moments. The caller freezes BN buffers, collects entry and candidate
    features on the same ordered panel and disables TF32 inside commit().
    """
    @torch.no_grad()
    def __init__(self, model, entry, width, risk="none", fixed=None):
        if risk not in ("none", "local", "isotropic"):
            raise ValueError(risk)
        if fixed is not None and not 0 <= fixed <= 1:
            raise ValueError(fixed)
        self.risk, self.fixed = risk, fixed
        self.width = width
        self.head = model.fc
        assert len(self.head.weight) % width == 0
        self.anchor = [(p, p.detach().clone()) for n, p in model.named_parameters()
                       if not n.startswith("fc.")]
        self.entry = entry.detach()
        _, self.x, self.penalty, gram = factor(self.entry.double())
        self.tri = torch.linalg.cholesky(gram)

    def energy(self, delta):
        value = contrast(delta @ self.head.weight[-self.width:].T).double()
        e = value.square().sum()
        y = value - value.mean(0)
        w = torch.cholesky_solve(self.x.T @ y, self.tri)
        r = (y-self.x @ w).square().sum() + self.penalty*w.square().sum()
        return e, r

    def hazard(self, delta):
        rows = self.head.weight[:-self.width].view(-1, self.width, delta.shape[1])
        if self.risk == "none" or not len(rows):
            return delta.new_zeros((), dtype=torch.double)
        old = (rows - rows.mean(1, keepdim=True)).flatten(0, 1)
        if self.risk == "local":
            return (delta @ old.T).double().square().sum()/len(rows)
        return delta.double().square().sum()*old.double().square().sum()/(len(rows)*delta.size(1))

    @torch.no_grad()
    def commit(self, candidate, logits, measure, scale=1):
        if scale < 1 or candidate.shape != self.entry.shape:
            raise ValueError("Invalid interval or panel")
        delta = candidate - self.entry
        target = contrast(logits[:, -self.width:])
        e, r = self.energy(delta)
        j = self.hazard(delta)
        a = r / (r + scale*(e-r+j)).clamp_min(1.e-14)
        if self.fixed is not None:
            a = a.new_tensor(self.fixed)
        fraction = float(a.clamp(0., 1.))
        if not 0 <= fraction <= 1:
            raise FloatingPointError("Nonfinite coefficient")
        for p, p0 in self.anchor:
            p.lerp_(p0, 1.-fraction)
        x = measure()
        w, b = transfer(x, target)
        self.head.weight[-self.width:].copy_(w)
        self.head.bias[-self.width:].copy_(b)
        error = (F.linear(x, w, b)-target).norm()/target.norm().clamp_min(1.e-8)
        nonlin = ((x-self.entry)-fraction*delta).norm()/delta.norm().clamp_min(1.e-8)
        log = torch.stack((e, r, j, a, error, nonlin))
        if not torch.isfinite(log).all():
            raise FloatingPointError("Nonfinite response")
        return x, dict(zip(("total", "residual", "history", "a", "fit", "nonlinear"), log.tolist()))
