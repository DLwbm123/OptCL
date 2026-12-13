"""Training probes and independent paired scoring. In-memory masks are never exported."""
from contextlib import contextmanager
import torch
from torch.nn import functional as F
from response_optimizer.cifar import strict
from paper_evidence.rotation.geometry import crossing_bound


@contextmanager
def measuring(t):
    flags = [(m, m.training) for m in t.model.modules()]
    t.model.eval()
    try:
        with strict():
            yield
    finally:
        for module, value in flags:
            module.training = value


def batches(t, ids, dev=False):
    if t.text:
        size = 64 if dev else 60
        for j in range(0, len(ids), size):
            yield t.task.scores(ids[j:j+size])
    else:
        for x, labels in t.task.seq.train.batches(ids):
            scores, y = t.predict(x, t.task.seq.lut[labels])
            yield scores.float(), y


def margins(z, y):
    target = y[:, None]
    return z.gather(1, target).flatten() - z.scatter(1, target, -torch.inf).max(1).values


def panel(t, ids, ref=None):
    """Return margins or dR/dW at the pilot on the first (risk) panel only."""
    if ref is None:
        with torch.no_grad(), measuring(t):
            return torch.cat([margins(z, y) for z, y in batches(t, ids)])
    acc = [torch.zeros_like(p) for p in t.matrices]
    first = 0
    with torch.enable_grad(), measuring(t):
        for z, y in batches(t, ids):
            m = margins(z, y)
            risk = crossing_bound(ref[first:first+len(y)], m) * (len(y)/len(ids))
            gs = torch.autograd.grad(risk, t.matrices)
            for total, grad in zip(acc, gs):
                total.add_(grad)
            first += len(y)
    assert first == len(ids)
    return torch.cat([p.flatten() for p in acc])


@torch.no_grad()
def observe(t, ids, group, dev):
    parts = []
    if t.text:
        local = t.task.by_order[15*group:15*(group+1)].sort().values
        seen = t.task.by_order[:30].sort().values
    with measuring(t):
        for z, y in batches(t, ids, dev):
            assert torch.isfinite(z).all()
            pred = z.argmax(1)
            if t.text:
                assert torch.isin(y, local).all()
                within = local[z[:, local].argmax(1)]
                restricted = seen[z[:, seen].argmax(1)]
                winner = t.task.lookup[pred]//15
            else:
                assert z.shape[1] == 20 and (y//10 == group).all()
                within = 10*group + z[:, 10*group:10*(group+1)].argmax(1)
                restricted = pred
                winner = pred//10
            parts.append((margins(z, y), pred == y, within == y, restricted == y,
                          (winner < 0) | (winner > 1), winner == 1-group,
                          F.cross_entropy(z, y, reduction="none")))
    return tuple(torch.cat(col) for col in zip(*parts))


@torch.no_grad()
def compare(current, base):
    m, correct, within, seen, outside, other, losses = current
    before, prev = base[:2]
    assert len(m) == len(before)
    assert (correct <= seen).all() and (seen <= within).all()
    def n(x):
        return int(x.sum())
    risk = float(crossing_bound(before.double(), m.double()))
    lost = n((before > 0) & (m <= 0))
    assert risk + 1e-12 >= lost/len(m)
    return dict(n=len(m), correct=n(correct), within=n(within), restricted=n(seen),
                outside=n(outside), other=n(other), ce=float(losses.double().mean()),
                won=n(~prev & correct), lost=n(prev & ~correct),
                strict_lost=lost, tie=n(m == 0), risk=risk)


@torch.no_grad()
def readout(t, parts, reference=None):
    valid = t.task.valid if t.text else t.task.seq.valid
    items = {"risk": (parts[0], 1, False), "check": (parts[1], 1, False),
             "old": (valid[0], 0, True), "new": (valid[1], 1, True)}
    obs = {k: observe(t, *spec) for k, spec in items.items()}
    if reference is None:
        reference = obs
    return {k: compare(v, reference[k]) for k, v in obs.items()}, obs
