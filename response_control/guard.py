"""A finite optimizer correction with a hard, current-panel classification test.

A caller supplies real trainable blocks and a deterministic function returning
the full logits and integer targets of the current *training* panel. No state
depends on held-out scores. The optional counterfactual is evaluation-only.
"""
from contextlib import contextmanager
import numpy as np
import torch

from .cuts import metric, plane, project


def margins(z, y):
    if z.ndim != 2 or len(y) != len(z) or z.shape[1] < 2 or y.ndim != 1:
        raise ValueError("expected one row of logits per target")
    competing, index = z.scatter(1, y[:, None], -torch.inf).max(1)
    m = z.gather(1, y[:, None]).flatten()-competing
    if not torch.isfinite(m).all():
        raise FloatingPointError("nonfinite margin")
    return m.double(), index


def old_scores(z, ids):
    a = z.index_select(1, ids).double()
    return (a-a.mean(1, keepdim=True)).flatten()


def gram(paths):
    """Only 2 L by L array entries survive this computation."""
    grams, errors = [], []
    for index, values in paths:
        d = torch.stack([b-a for a,b in zip(values, values[1:])])
        d = d[np.argsort(index).tolist()]
        errors.append((d.sum(0)-(values[-1]-values[0])).abs().max())
        grams.append(d@d.T)
    return metric(torch.stack(grams).cpu().numpy()), float(torch.stack(errors).max())


def active(z, y, end, target, useful, mean_only):
    """Freeze the currently worst competitor for each row of an aggregate cut."""
    m, k = margins(z.detach(), y)
    missing = target-m
    if mean_only:
        w = useful.double()
    else:
        w = missing.clamp_min(0.)*useful
    if float(w.sum()) == 0.:
        return None
    w = w/w.sum()
    violation = float(w@missing)
    if violation <= 0.:
        return None
    index = torch.arange(len(k), device=y.device)
    endpoint = end[index, y].double()-end[index, k].double()
    improvement = float(w@(endpoint-m))
    if improvement < violation-1.e-10:
        raise ArithmeticError("inconsistent endpoint or competitor")
    return w, k, violation, improvement


class MarginGuard:
    modes = ("guard", "scalar", "isotropic", "tangent", "average")

    def __init__(self, blocks, mode="guard", budget=8):
        groups = tuple(tuple(g) for g in blocks)
        if not groups or not all(groups) or mode not in self.modes or budget < 1:
            raise ValueError("need non-empty blocks and a supported correction")
        self.mode, self.budget = mode, budget
        self.params = tuple(p for g in groups for p in g)
        self.ids = [i for i, g in enumerate(groups) for _ in g]
        if (len(set(map(id, self.params))) != len(self.params)
                or len({p.device for p in self.params}) != 1
                or any(not p.requires_grad or p.dtype != torch.float32 for p in self.params)):
            raise ValueError("expected disjoint FP32 trainable parameters")
        self.n = len(groups)
        self.entry = self.end = self.accepted = None

    @torch.no_grad()
    def begin(self):
        if self.entry is not None:
            raise RuntimeError("previous proposal is still open")
        self.entry = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def _set(self, a):
        if len(a) != self.n or np.min(a) < 0 or np.max(a) > 1:
            raise ValueError("invalid block fractions")
        for p, x, y, i in zip(self.params, self.entry, self.end, self.ids):
            v = float(a[i])
            if v == 0. or v == 1.:
                p.copy_(x if v == 0. else y)
            else:
                torch.lerp(x, y, v, out=p)

    @torch.no_grad()
    def _geometry(self, infer, ids, z):
        n = self.n
        if self.mode in ("isotropic", "scalar"):
            return np.eye(n)/n, 0.
        before = np.zeros(n)
        self._set(before)
        origin = old_scores(infer(), ids)
        end = old_scores(z, ids)
        paths = []
        for index in (list(range(n)), list(range(n-1, -1, -1))):
            x, values = before.copy(), [origin]
            for i in index[:-1]:
                x[i] = 1.
                self._set(x)
                values.append(old_scores(infer(), ids))
            paths.append((index, values+[end]))
        return gram(paths)

    def _derivative(self, z, y, other, weights):
        rows = torch.arange(len(y), device=y.device)
        psi = weights@(z[rows,y].double()-z[rows,other].double())
        grads = torch.autograd.grad(psi, self.params)
        result = torch.zeros(self.n, dtype=torch.float64, device=z.device)
        for g,x,u,i in zip(grads, self.entry, self.end, self.ids):
            result[i].add_(torch.sum(g.detach()*(u-x), dtype=torch.float64))
        if not torch.isfinite(result).all():
            raise FloatingPointError("nonfinite directional score")
        return result.cpu().numpy()

    @torch.no_grad()
    def commit(self, panel, old):
        if self.entry is None or self.end is not None:
            raise RuntimeError("call begin before base training and commit once")
        self.end = [p.detach().clone() for p in self.params]
        try:
            return self._decide(panel, old)
        except BaseException:
            self._set(np.ones(self.n))
            self.release()
            raise

    def _decide(self, panel, old):
        end, y = panel()
        end, y = end.detach().float(), y.detach()
        before, _ = margins(end, y)
        useful = before > 0.
        if not bool(useful.any()):
            raise ArithmeticError("no correctly separated training examples")
        target = .5*before
        if len(old) < 2:
            raise ValueError("use only after an earlier group is available")
        forwards = 1
        def infer():
            nonlocal forwards
            z, labels = panel()
            forwards += 1
            if not torch.equal(y, labels):
                raise ValueError("panel changed during correction")
            return z.float()

        M, residual = self._geometry(infer, old, end)
        one = np.ones(self.n)
        a = np.zeros(self.n)
        full = float(one@M@one)
        scalar = self.mode == "scalar"
        average = self.mode == "average"
        cuts, records = [], []
        for t in range(self.budget+1):
            self._set(a)
            with torch.set_grad_enabled(not scalar and t < self.budget):
                z = infer()
                selection = active(z, y, end, target, useful, average)
                if selection is None or t == self.budget:
                    z = z.detach()
                    break
                w, k, gap, gain = selection
                if not scalar:
                    g = self._derivative(z, y, k, w)
                del z
            if scalar:
                step = min(1., gap/gain)
                a = np.clip(a+(1.-a)*step, 0., 1.)
                records.append(dict(energy=float(a@M@a), scalar=float(a[0])))
            else:
                normal, rhs, rec = plane(M, a, g, gap, gain, self.mode=="tangent")
                cuts.append((normal, rhs))
                b, cert = project(M, cuts)
                dx = b-a
                records.append(dict(**rec, **cert,
                    increase=float(b@M@b-a@M@a-dx@M@dx),
                    movement_gap=float(dx@M@dx-rec["minimum"])))
                a = b

        # A grad-enabled kernel may round differently from inference. Repeat the
        # guard in the inference context used to measure the base proposal.
        z = infer()
        fraction = 0.
        if active(z, y, end, target, useful, average) is not None:
            for fraction in (.5, .75, .875, .9375, 1.):
                b = a+fraction*(1.-a) if fraction < 1 else one
                self._set(b)
                z = infer()
                if active(z, y, end, target, useful, average) is None:
                    a = b.copy()
                    break
            else:
                raise ArithmeticError("failed to recover deterministic proposal")
        final, _ = margins(z, y)
        gaps = (final-target)[useful]
        worst = float(gaps.min())
        if (not average and worst < 0.) or (average and float(gaps.mean()) < -1.e-10):
            raise ArithmeticError("training guard failure")

        self.accepted = a.copy()
        energy = float((a@M@a)/full)
        if energy > 1.+1.e-7:
            raise ArithmeticError("unexpected objective increase")
        self.ray = min(1., np.sqrt(energy))
        same = float(records[-1]["scalar"]) if records else 0.
        return dict(coefficients=a.tolist(), relative_energy=energy,
                    matched=float(self.ray), scalar_min=same, shift=fraction,
                    scalar_excess=same**2-energy, telescoping=residual,
                    protected=int(useful.sum()), missed=int((gaps<0).sum()),
                    lost=int((final[useful]<=0).sum()), panel=len(y),
                    worst=worst, mean_gap=float(gaps.mean()),
                    forward=forwards, backward=0 if scalar else len(records), cuts=records)

    @contextmanager
    def equal_cost(self):
        """Evaluation-only common fraction with the same quadratic energy."""
        if self.accepted is None:
            raise RuntimeError("commit before asking for a diagnostic")
        try:
            self._set(np.full(self.n, self.ray))
            yield
        finally:
            self._set(self.accepted)

    def release(self):
        self.end = self.entry = self.accepted = None
