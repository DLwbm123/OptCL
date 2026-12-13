"""Two-task endpoint intervention. The controller only receives training response callbacks."""
import numpy as np
import torch
from scipy.optimize import lsq_linear


def pack(xs):
    return torch.cat([p.detach().reshape(-1) for p in xs])


@torch.no_grad()
def write(params, flat):
    offset = 0
    for p in params:
        p.copy_(flat.narrow(0, offset, p.numel()).view_as(p))
        offset += p.numel()
    assert offset == flat.numel()


def unit(x):
    return x / x.norm().clamp_min(1e-16)


def remember(params, observe, groups):
    # Four output-energy derivatives, no images or targets retained.
    rows = []
    for i in range(groups):
        z = observe(i).float()
        rows.append(unit(pack(torch.autograd.grad(z.square().mean(), params))))
    return torch.stack(rows)


def solve(x, y, penalty):
    # Response columns may be large. Reduce to a tiny quadratic in double precision.
    gram = x.T @ x
    idx = np.arange(1, len(gram))
    gram[idx, idx] += penalty
    rhs = -(x.T @ y)
    eig, vec = np.linalg.eigh(gram)
    mask = eig > 1e-13
    if not mask.any():
        return np.zeros(len(rhs)), 0.
    root = np.sqrt(eig[mask])
    reduced = root[:, None] * vec[:, mask].T
    target = (vec[:, mask].T @ rhs) / root
    lo = np.full(len(rhs), -0.5)
    lo[0] = 0.
    result = lsq_linear(reduced, target, bounds=(lo, np.r_[1., -lo[1:]]),
                        method="bvls", tol=1e-12)
    v = result.x
    g = gram @ v - rhs
    kkt = np.max(np.abs(v - np.clip(v-g, lo, np.r_[1., -lo[1:]])))
    assert result.success and kkt < 1e-6 and np.isfinite(v).all()
    return v, float(kkt)


def intervene(shared, comp, origin, history, observe, cfg):
    """Choose all actions without accessing any evaluation routine or data."""
    params = shared + comp
    assert len(set(map(id, params))) == len(params) and history.shape[1] == len(origin)
    n = sum(p.numel() for p in shared)
    full = pack(params)
    delta = full - origin
    ds, dc = delta[:n], delta[n:]
    assert ds.norm() > 0 and dc.norm() > 0 and torch.isfinite(history).all()
    groups, reg = cfg["groups"], cfg["penalty"]
    radius = float(dc.norm())
    old_s, old_c = history[:, :n] @ ds, history[:, n:] @ dc
    old = old_s + old_c
    hist_scale = max(float(old.norm()), 0.1*float(torch.cat((old_s, old_c)).norm()), 1e-12)
    @torch.no_grad()
    def read():
        return torch.cat([observe(i).detach().float().flatten() for i in range(groups)])

    target = read()
    write(shared, origin[:n])
    removed = read() - target
    norm = max(float(removed.norm()), 1e-9)
    # First basis direction is the actual compensator displacement. Additional
    # directions are negative VJPs of current residuals and historical risk.
    directions = [dc/radius]
    def extend(v):
        w = unit(v)
        for _ in range(2):
            for q in directions:
                w = w - torch.dot(w, q)*q
        if float(w.norm()) > 1e-4:
            directions.append(unit(w))
    for i, t in enumerate(target.chunk(groups)):
        value = observe(i).float().flatten()
        err = (value - t).square().mean()
        extend(-pack(torch.autograd.grad(err, comp)))
    extend(-(history[:, n:].T @ old))
    basis = torch.stack(directions)
    assert float((basis @ basis.T - torch.eye(len(basis), device=full.device)).abs().max()) < 1e-4
    eps = cfg["radius"]
    write(shared, full[:n])
    cols = [removed]
    for v in basis:
        write(comp, full[n:] + (eps*radius)*v)
        plus = read()
        write(comp, full[n:] - (eps*radius)*v)
        cols.append((plus-read()) / (2*eps))
    write(params, full)
    cur = torch.stack(cols, dim=1).double()/norm
    hist = torch.cat((-old_s[:, None], radius*(history[:, n:] @ basis.T)), dim=1)
    mat = torch.cat((cur, hist.double()/hist_scale)).cpu().numpy()
    offset = np.r_[np.zeros(target.numel()), old.cpu().double().numpy()/hist_scale]
    width = mat.shape[1]

    def point(v):
        x = full.clone()
        x[:n].sub_(ds, alpha=float(v[0]))
        b = torch.as_tensor(v[1:], device=x.device, dtype=x.dtype)
        x[n:].add_(b @ basis, alpha=radius)
        return x

    @torch.no_grad()
    def assess(v):
        x = point(v)
        write(params, x)
        new_cost = float(((read()-target)/norm).double().square().sum())
        past_cost = float(((history @ (x-origin))/hist_scale).double().square().sum())
        price = float(reg*np.dot(v[1:], v[1:]))
        return dict(v=v.tolist(), current=new_cost, history=past_cost, price=price,
                    cost=new_cost+past_cost+price,
                    proxy=float(np.square(mat @ v + offset).sum())+price)

    actions = {"base": assess(np.zeros(width))}
    for key, k in (("protected", 1), ("scale", 2), ("joint", width)):
        v, kkt = solve(mat[:, :k], offset, reg)
        trials = [assess(np.pad(v*f, (0, width-k))) for f in cfg["halves"]]
        chosen = min(trials, key=lambda z:z["cost"])
        actions[key] = dict(chosen, kkt=kkt, proposed=v.tolist(),
                            trial_costs=[q["cost"] for q in trials])
    actions["matched"] = assess(np.r_[actions["joint"]["v"][0], np.zeros(width-1)])
    write(params, full)
    assert torch.equal(pack(params), full)
    points = {k:point(np.array(a["v"])) for k,a in actions.items()}
    assert torch.equal(points["joint"][:n], points["matched"][:n])
    assert torch.equal(points["matched"][n:], full[n:])
    assert torch.equal(points["protected"][n:], full[n:])
    audit = dict(shared=ds.numel(), comp=dc.numel(), memory_bytes=history.numel()*history.element_size(),
                 basis=len(basis), target=target.numel(), new_norm=norm, old_norm=hist_scale,
                 actions=actions)
    return points, audit
