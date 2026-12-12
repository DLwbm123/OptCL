"""Minimize squared background displacement subject to a one-sided moment bound."""
import torch


def solve(mu, covariance, x, r, k, intercept_only=False):
    x = x.double()
    r = r.double()
    m = x.mean(0)
    center = r.mean()
    d = m-mu
    xc, rc = x-m, r-center
    cov = xc.T @ xc / len(x)
    cross = xc.T @ rc / len(x)
    variance = rc.square().mean()
    metric = covariance.clone()
    metric.diagonal().add_(metric.trace()/len(m))
    w = torch.zeros_like(d)

    def terms(v):
        cv = cov @ v
        std = (variance-2*cross.dot(v)+cv.dot(v)).clamp_min(1e-16).sqrt()
        gap = center-d.dot(v)+k*std
        pos = gap.clamp_min(0)
        unit = (cv-cross)/std
        grad = k*unit-d
        mv = metric @ v
        return v.dot(mv) + pos.square(), pos, mv+pos*grad, grad, unit, std

    initial = center+k*variance.sqrt()
    if not intercept_only and initial > 0:
        for _ in range(25):
            value, active, gradient, slope, unit, std = terms(w)
            if gradient.norm() < 1e-9 * (1+initial.abs()*d.norm()):
                break
            hessian = metric + torch.outer(slope, slope) + k*active/std*(cov-torch.outer(unit, unit))
            step = torch.linalg.solve(hessian, gradient)
            scale = 1.
            for _ in range(24):
                candidate = w - scale*step
                if terms(candidate)[0] <= value - .0001*scale*gradient.dot(step):
                    break
                scale *= .5
            w = candidate
    value, pos, gradient, *rest = terms(w)
    b = pos - w.dot(mu)
    margin = x @ w + b - r
    residual = float(gradient.norm() / (1+initial.abs()*d.norm()))
    slack = float(margin.mean()-k*margin.std(correction=0))
    assert torch.isfinite(value) and (intercept_only or residual < 5.e-5) and slack > -1.e-6
    return w.float(), b.float(), dict(kkt=None if intercept_only else residual,
                                      before=float(initial), slack=slack, cost=float(value),
                                      coverage=float((margin>0).double().mean()))
