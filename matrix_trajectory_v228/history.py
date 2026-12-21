"""Task-local streaming estimates and a bounded bank of low-rank observations.

All leading batch dimensions refer to same-shaped *parameters*. No samples,
activations or task-specific gradients are required. Statistics are FP64.
"""
from itertools import combinations, product
import math

import torch


def two_windows(c1, c2, tol=1e-10):
    """Maximize the weaker Rayleigh quotient. Tiny CPU matrices at a boundary."""
    diff = c1 - c2
    lower, upper, best = -math.inf, math.inf, None

    def visit(t):
        nonlocal lower, upper, best
        e, u = torch.linalg.eigh(c2 + t * diff)
        upper = min(upper, float(e[-1]))
        # At a kink the leading eigenvector returned by eigh alone need not
        # achieve the minimax value. Mix extreme slopes in the top eigenspace.
        tied = u[:, e >= e[-1] - .1 * tol * max(abs(float(e[-1])), 1e-12)]
        v, w = torch.linalg.eigh(tied.T @ diff @ tied)
        a, b = float(v[0]), float(v[-1])
        if a < 0 < b:
            h = tied @ (math.sqrt(b/(b-a)) * w[:, 0] + math.sqrt(-a/(b-a)) * w[:, -1])
        else:
            h = tied @ w[:, 0 if a >= 0 else -1]
        h = h / h.norm()
        score = min(float(h @ c1 @ h), float(h @ c2 @ h))
        if score > lower:
            best = h if h[h.abs().argmax()] >= 0 else -h
            lower = score
        return float(u[:, -1] @ diff @ u[:, -1])

    visit(0.)
    visit(1.)
    lo, hi = 0., 1.
    for _ in range(64):
        if upper - lower <= tol * max(upper, 1e-12):
            break
        mid = (lo + hi) / 2
        if visit(mid) > 0:
            hi = mid
        else:
            lo = mid
    if best is None or not math.isfinite(upper) or upper - lower > tol * max(upper, 1e-12):
        raise ArithmeticError("uncertified direction in the two training windows")
    return best, lower, upper


def side_basis(probe, action, width):
    """Thin Nyström factors. Zero-pad lost rank instead of inventing a basis."""
    small = probe.mT @ action
    values, rot = torch.linalg.eigh((small + small.mT) * .5)
    keep = values > 1e-12 * values[:, -1:].clamp_min(0)
    inv = torch.where(keep, values.clamp_min(1e-300).rsqrt(), 0.)
    thin = action @ (rot * inv[:, None, :])
    u, singular, _ = torch.linalg.svd(thin, full_matrices=False)
    return u[:, :, :width] * (singular[:, :width] > 1e-12 * singular[:, :1])[:, None, :]


def _probes(shape, device, seeds):
    _, m, n = shape
    generators = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]

    def make(d):
        return torch.stack([torch.randn(d, min(d, 4), dtype=torch.double, generator=gen)
                            for gen in generators]).to(device)

    left, right = make(m), make(n)
    return dict(left=left, right=right, yl=torch.zeros_like(left), yr=torch.zeros_like(right))


def observe(old, g, delta, index, steps, seeds, rule):
    """Propose the next observer state without mutating the committed state."""
    w = steps // 10
    if not w or rule in ("Free", "Match"):
        return {}
    b, m, n = g.shape
    r = min(2, m, n)
    n1 = (steps - 2*w) // 2
    end2 = steps - w
    out = old.copy()
    if rule in ("H0L", "H0S"):
        # Original first nonzero gradient basis, same suffix statistics as H1.
        if not index:
            out.update(u=g.new_zeros(b, m, r), v=g.new_zeros(b, n, r), pending=list(range(b)))
        if out["pending"]:
            from matrix_trajectory_v226.optimizer import basis
            u, v = out["u"].clone(), out["v"].clone()
            remaining = []
            for i in out["pending"]:
                if g[i].count_nonzero():
                    gen = torch.Generator(device="cpu").manual_seed(seeds[i])
                    a, c = basis(g[i].cpu(), r, gen)
                    u[i], v[i] = a.to(g), c.to(g)
                else:
                    remaining.append(i)
            out.update(u=u, v=v, pending=remaining)
    elif index < w:
        if not index:
            out = _probes(g.shape, g.device, seeds)
        out["yl"] = out["yl"] + g @ (g.mT @ out["left"])
        out["yr"] = out["yr"] + g.mT @ (g @ out["right"])
        if index + 1 == w:
            out = dict(u=side_basis(out["left"], out["yl"], r),
                       v=side_basis(out["right"], out["yr"], r))
    if index < w:
        return out

    if index == w:
        d = r*r
        out.update(C=g.new_zeros(b, 3, d, d), b=g.new_zeros(b, d),
                   R=g.new_zeros(b, d, d), log_t=g.new_zeros(b, 3))
    u, v = out["u"], out["v"]
    c = (u.mT @ (g @ v)).flatten(1)
    d = (u.mT @ (delta @ v)).flatten(1)
    part = 0 if index < w + n1 else (1 if index < end2 else 2)
    out["C"] = out["C"].clone()
    out["C"][:, part] += c[:, :, None] * c[:, None, :]
    out["b"] = out["b"] + d
    out["R"] = out["R"] + d[:, :, None] * d[:, None, :]

    if index + 1 == end2:
        # Freeze BEFORE reading any tail gradient. All eigensystems are <= 4x4.
        train = out["C"][:, :2].cpu()
        choices = []
        for one, two in train:
            x, y = one / n1, two / (steps - 2*w - n1)
            if rule in ("H0L", "H0S", "Basis"):
                values, vec = torch.linalg.eigh(.5 * (x+y))
                tied = vec[:, values >= values[-1] - 1e-12 * values[-1].abs()]
                proj = tied @ tied.T
                h = proj[:, proj.diag().argmax()]
                choices.append((h / h.norm(), float(values[-1]), float(values[-1])))
            else:
                choices.append(two_windows(x, y))
        out["h"] = torch.stack([z[0] for z in choices]).to(g)
        out["bounds"] = g.new_tensor([z[1:] for z in choices])
        out["fractions"] = g.new_tensor([1/16, 1/4, 1/2])
    if part == 2:
        score = ((c * out["h"]).sum(1, keepdim=True).square() * (m*n)).clamp_max(8.)
        out["log_t"] = out["log_t"] + torch.log1p((score-1) * out["fractions"])
    return out


def candidates(state, shape, steps, stage, rule):
    """At most one new record per block. Also audit every rejected candidate."""
    batch, m, n = shape
    if not state:
        return [(None, dict(registered=False, observed=False)) for _ in range(batch)]
    w = steps // 10
    n1 = (steps - 2*w)//2
    v = {k: x.cpu() for k, x in state.items() if isinstance(x, torch.Tensor)}
    c = v["C"] / v["C"].new_tensor([n1, steps - 2*w - n1, w])[None, :, None, None]
    log_e = torch.logsumexp(v["log_t"], dim=1) - math.log(3)
    results = []
    for i in range(batch):
        h = v["h"][i]
        energy = (h @ c[i] @ h).clamp_min(0.).tolist()
        lower, upper = v["bounds"][i].tolist()
        excess = max(0., min(energy) - 1/(m*n))
        confidence = excess / max(*energy, 1e-12)
        rms = float((h @ v["b"][i]).square() + h @ v["R"][i] @ h)
        base = .25 * math.sqrt(max(rms/2, 0.))
        weight, radius = excess, base
        passed = float(log_e[i]) >= math.log(20.)
        if rule in ("H0L", "H0S", "Basis", "Min"):
            weight = max(lower, 0.)
            eligible = True
        else:
            eligible = passed or rule == "NoTest"
            if confidence > 0 and rule != "NoWeight":
                radius /= math.sqrt(confidence)
        item = None
        if not all(math.isfinite(a) for a in (*energy, radius, weight, lower, upper, float(log_e[i]))):
            raise ArithmeticError("nonfinite direction statistic")
        if eligible and weight > 0 and base > 0:
            left = v["u"][i] @ h.reshape(v["u"].size(-1), -1)
            right = v["v"][i].clone()
            length = math.sqrt(float(((left.T @ left) * (right.T @ right)).sum()))
            if not math.isclose(length, 1., abs_tol=1e-8):
                raise ArithmeticError("direction outside a nonzero basis")
            item = dict(L=left/length, V=right, B=radius/length, z=0., weight=weight, born=stage)
            if rule == "Path":
                item["q"] = 0.
        reason = ("tail_test" if not eligible else "low_energy" if weight <= 0
                  else "zero_radius" if base <= 0 else "eligible")
        info = dict(observed=True, registered=item is not None, eligibility=reason, energy=energy,
                    core_energy=c[i].diagonal(dim1=-2, dim2=-1).sum(1).tolist(),
                    log_e=float(log_e[i]), tail_pass=passed, confidence=confidence,
                    lower=lower, upper=upper, base_radius=base, radius=radius)
        results.append((item, info))
    return results


def geometry(records):
    """Gram via factor contractions. Neither operand is flattened to mn."""
    left = torch.stack([r["L"] for r in records])
    right = torch.stack([r["V"] for r in records])
    return ((left[:, None].mT @ left) * (right[:, None].mT @ right)).sum((-2, -1))


def select(records):
    if not records:
        return []
    if len(records) > 5:
        raise ValueError("only one insertion per task is allowed")
    q = geometry(records)
    for size in range(min(4, len(records)), 0, -1):
        best, score = None, -math.inf
        for ids in combinations(range(len(records)), size):
            sub = q[list(ids)][:, list(ids)]
            eig = torch.linalg.eigvalsh(sub)
            if eig[0] < .001:
                continue
            value = float(eig.log().sum()) + sum(math.log(records[i]["weight"]) for i in ids)
            if value > score:
                score, best = value, [records[j] for j in ids]
        if best is not None:
            return best
    return []


class Bank:
    """Static low-rank factors and all principal inverses for one shape group.

    Dummy slots carry zero factors and an identity diagonal in the padded
    Gram. Their multipliers must be zero. Only z (and optional q) change.
    """
    def __init__(self, shape, device, records, path=False):
        b, m, n = shape
        r = self.r = min(2, m, n)
        k = self.k = max(map(len, records))
        if len(records) != b or k > 4:
            raise ValueError("invalid history shape")
        self.records = records
        left = torch.zeros(b, m, k*r, dtype=torch.double)
        right = torch.zeros(b, n, k*r, dtype=torch.double)
        data = torch.zeros(3, b, k, dtype=torch.double)
        data[0].fill_(1.)
        gram = torch.eye(k, dtype=torch.double).repeat(b, 1, 1)
        for i, row in enumerate(records):
            if row:
                block = geometry(row)
                if (not torch.isfinite(block).all() or torch.linalg.eigvalsh(block)[0] < .001
                        or (block.diagonal()-1).abs().max() > 1e-8):
                    raise ValueError(f"invalid Gram in block {i}: {block.tolist()}")
                gram[i, :len(row), :len(row)] = block
            for j, rec in enumerate(row):
                z, radius, q = rec["z"], rec["B"], rec.get("q", 0.)
                if (not 0 < radius < math.inf or not abs(z) <= radius or not rec["weight"] > 0
                        or (path and (q < 0 or z*z-q > .5*radius**2))):
                    raise ValueError("infeasible stored observation")
                left[i, :, j*r:(j+1)*r] = rec["L"]
                right[i, :, j*r:(j+1)*r] = rec["V"]
                data[:, i, j] = torch.tensor([radius, z, q], dtype=torch.double)
        self.left, self.right = left.to(device), right.to(device)
        self.radius, self.z, q = data.to(device).unbind()
        self.q = q if path else None
        self.gram = gram.to(device)
        if not k:
            return
        # Invert each independent active subset once per task, including the
        # empty one. Rows outside a subset are masked out after inversion.
        patterns = torch.tensor(list(product((0, 1, -1), repeat=k)), dtype=torch.int8)
        active, lookup = torch.unique(patterns.ne(0), dim=0, return_inverse=True)
        both = active[:, :, None] & active[:, None, :]
        systems = gram[:, None] * both + torch.diag_embed((~active).double())
        inverse = torch.linalg.inv(systems) * both
        self.inv = torch.linalg.inv(gram).to(device)
        self.faces = patterns.to(device)
        self.inverse = inverse[:, lookup].to(device)

    def obs(self, x):
        if not self.k:
            return x.new_empty(len(x), 0)
        return ((x @ self.right) * self.left).reshape(len(x), x.size(1), self.k, self.r).sum((1, 3))

    def lift(self, y):
        weighted = self.left.reshape(len(y), -1, self.k, self.r) * y[:, None, :, None]
        return weighted.flatten(2) @ self.right.mT

    def intervals(self, scale):
        lo, hi = -self.radius - self.z, self.radius - self.z
        if self.q is not None:
            spare = (.5*self.radius.square() + self.q - self.z.square()).clamp_min(0.)
            edge = spare / (2 * torch.where(self.z == 0, 1., self.z))
            lo = torch.where(self.z < 0, torch.maximum(lo, edge), lo)
            hi = torch.where(self.z > 0, torch.minimum(hi, edge), hi)
        return lo/scale, hi/scale

    def export(self):
        z = self.z.tolist()
        q = self.q.tolist() if self.q is not None else None
        return [[dict(item, z=z[i][j], **({"q": q[i][j]} if q is not None else {}))
                 for j, item in enumerate(rows)] for i, rows in enumerate(self.records)]
