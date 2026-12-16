"""Information projection of an input-space covariance at a task boundary."""
import math
import torch
import torch.nn.functional as F


def fit(moment, previous, bound):
    """For M=B B^T and tr(C)=1, update M so tr(C M) <= bound."""
    assert 0 < bound < 1 and moment.ndim == 2 and moment.shape[0] == moment.shape[1]
    d = moment.size(0)
    old = torch.eye(d, dtype=torch.float64) if previous is None else previous.detach().cpu().double()
    assert old.shape == (d, d)
    c = moment.detach().cpu().double()
    c = .5*(c+c.T)
    scale = c.trace().item()
    assert math.isfinite(scale) and scale >= 0
    if scale:
        c.div_(scale)
    gram = old.T @ c @ old
    before = float(gram.trace())
    price = 0.
    if before > bound:
        s, q = torch.linalg.eigh(.5*(gram+gram.T))
        assert s.min() > -1e-6 and s.max() <= 1.00001
        s = s.clamp_min(0.)
        lo, hi = 0., d/bound
        for _ in range(56):
            trial = .5*(lo+hi)
            if (s/(1+trial*s)).sum().item() > bound:
                lo = trial
            else:
                hi = trial
        price = hi
        factor = (1+price*s).rsqrt()
        new = old @ ((q*factor) @ q.T)
    else:
        new = old
    saved = new.float()
    check = saved.double()
    after = float((check*(c @ check)).sum())
    assert -1e-6 <= after <= min(before, bound)+2e-6
    if price:
        assert abs(after-bound) <= 2e-6
    stats = dict(d=d, before=before, after=after, price=price,
                 gain_sq=float(check.square().sum())/d,
                 energy=scale)
    return saved.to(moment.device), stats


def rows(module, x, width, generator):
    if isinstance(module, torch.nn.Linear):
        return x.reshape(-1, x.shape[-1])
    assert isinstance(module, torch.nn.Conv2d) and module.groups == 1 and module.padding_mode == "zeros"
    z = F.unfold(x, module.kernel_size, module.dilation, module.padding, module.stride).transpose(1, 2)
    b, count, n = z.shape
    if count <= width:
        return z.reshape(-1, n)
    index = torch.randint(count, (b, width, 1), generator=generator, device=x.device)
    return z.gather(1, index.expand(-1, -1, n)).reshape(-1, n)


@torch.no_grad()
def observe(model, parameters, view, seed, plan, old, fitter=fit):
    """Observe only the just-finished task, on the restored weights."""
    device = parameters[0].device
    rand = torch.Generator(device=device).manual_seed(seed)
    lookup = {m.weight: m for m in model.modules() if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))}
    assert all(p in lookup for p in parameters)
    moments = [p.new_zeros((p[0].numel(), p[0].numel())) for p in parameters]
    sizes = [0]*len(parameters)
    states = [(m, m.training) for m in model.modules()]
    def hook(i):
        def accumulate(module, args):
            a = rows(module, args[0].detach(), plan["patches"], rand)
            sizes[i] += a.size(0)
            moments[i].addmm_(a.T, a)
        return accumulate
    handles = [lookup[p].register_forward_pre_hook(hook(i)) for i, p in enumerate(parameters)]
    try:
        model.eval()
        g = torch.Generator().manual_seed(seed)
        ids = torch.randperm(len(view), generator=g)[:plan["examples"]].tolist()
        assert len(ids) == plan["examples"] and len(ids) % 64 == 0
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
            for start in range(0, len(ids), 64):
                x = torch.stack([view[i][0] for i in ids[start:start+64]])
                model(x.to(device))
    finally:
        for h in handles:
            h.remove()
        for m, flag in states:
            m.training = flag
    assert all(n >= plan["examples"] for n in sizes)
    history, log = [], []
    for i, moment in enumerate(moments):
        b, stats = fitter(moment, None if old is None else old[i], plan["radius"])
        history.append(b)
        log.append(dict(matrix=i, rows=sizes[i], **stats))
    return history, log


def transform(gradient, factor, metric):
    """Return an ellipsoid step with unit internal Frobenius norm."""
    h = gradient if factor is None else gradient @ factor
    transpose = h.shape[-2] > h.shape[-1]
    z = h.transpose(-2, -1) if transpose else h
    u = metric(z) @ z
    if transpose:
        u = u.transpose(-2, -1)
    unit = u / u.square().sum((-2,-1), keepdim=True).sqrt().clamp_min(1e-20)
    return unit if factor is None else unit @ factor.transpose(-2,-1)
