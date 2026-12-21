"""Joint quartic subproblems in FP64. The largest face system has five rows."""
import math
import torch

from .history import Bank

A0 = 0.6823278038280193
PROJECTION_TOL = 1e-10


def dot(a, b):
    return (a*b).sum((-1, -2))


def scale(a, x):
    return a[:, None, None] * x


def objective(x, g, beta):
    gram = x @ x.mT
    return .5 * dot(x, x) + .25 * beta * dot(gram, gram) - dot(g, x)


def _ray(v, g, beta):
    """Minimize on [0,v]. Only solve the cubic for an interior positive root."""
    a = dot(v, v)
    vv = v @ v.mT
    d = beta * dot(vv, vv)
    r = dot(g, v).clamp_min(0.)
    denom = torch.where(a > 0, a, 1.)
    ratio = torch.where(r < a+d, r / denom, 0.)
    z = (d / denom) * ratio.square()
    sh = torch.sinh(torch.asinh(1.5 * torch.sqrt(3*z))/3)
    t = torch.where(r >= a+d, 1., ratio * (3 / (3+4*sh.square())))
    return scale(t, v)


def chord(x, d, h, gram, beta):
    """Minimize the quartic on a feasible chord, retaining the safe step."""
    cross = x @ d.mT
    cross = cross + cross.mT
    dd = d @ d.mT
    c0 = dot(h, d)
    c1 = dot(d, d) + beta * (.5 * dot(cross, cross) + dot(gram, dd))
    c2 = 1.5 * beta * dot(cross, dd)
    c3 = beta * dot(dd, dd)
    lo, hi = torch.zeros_like(c0), torch.ones_like(c0)
    for _ in range(14):
        mid = (lo+hi)/2
        negative = ((c3*mid+c2)*mid+c1)*mid+c0 < 0
        lo, hi = torch.where(negative, mid, lo), torch.where(negative, hi, mid)
    t = torch.where(c0+c1+c2+c3 <= 0, 1., (lo+hi)/2)
    safe = 1/(1+12*beta)

    def change(a):
        return a*(c0+a*(.5*c1+a*(c2/3+a*.25*c3)))

    t = torch.where(change(t) <= change(safe), t, safe)
    t = torch.where((change(t) < 0) & (c0 < 0), t, 0.)
    return x + scale(t, d)


class Problem:
    """Keep a single driver, beta, box, and work floor throughout the solve."""
    def __init__(self, g, bank: Bank, size, tau):
        self.g, self.bank = g, bank
        self.gg = dot(g, g)
        gram = g @ g.mT
        self.beta = torch.where(self.gg > 0, dot(gram, gram).reciprocal(), 0.)
        self.lo, self.hi = bank.intervals(size)
        self.u = bank.obs(g)
        self.zero = torch.zeros_like(self.gg)
        self.clipped = ((A0*self.u > self.hi) | (A0*self.u < self.lo)).any(1)
        if bank.k:
            # W is the zero-padded inverse for one of the 3^K signed faces.
            # Analytically eliminate the extra -g row via its Schur complement.
            self.wu = (bank.inverse @ self.u[:, None, :, None]).squeeze(-1)
            self.schur = self.gg[:, None] - (self.wu * self.u[:, None, :]).sum(2)
        v, y, _, valid = self.project(A0*g, self.lo, self.hi)
        # At an origin face the exact projection can vanish by cancellation.
        # Certify zero against the normal cone BEFORE constructing any floor.
        # Never discard a tiny but positive endpoint or relax a computed p.
        support = torch.where(y < 0, self.lo, self.hi)
        through_zero = ((y == 0) | (support == 0)).all(1)
        roundoff = 64 * torch.finfo(g.dtype).eps * (A0 + y.abs().sum(1))
        self.zero_face = through_zero & (dot(v, v) <= roundoff.square()) & (self.gg > 0)
        v = torch.where(self.zero_face[:, None, None], 0., v)
        self.anchor = _ray(v, g, self.beta)
        self.reference = dot(g, self.anchor).clamp_min(0.)
        self.floor = tau * self.reference
        self.valid = valid

    def project(self, x, lo, hi, floor=None):
        """Projection with signed history multipliers y and a nonnegative mu.

        With face endpoints b, y0=W(Px-b), y=y0+mu W(Pg), and the projected
        point is x-P*y+mu g. Impose sign, complementarity and ALL primal rows.
        This uses O(batch * 3^K * K^2) small scalars, no dense stack of atoms.
        """
        bank = self.bank
        gx = dot(self.g, x)
        if not bank.k:
            mu = self.zero if floor is None else (floor-gx).clamp_min(0.) / self.gg.clamp_min(1.)
            return x + scale(mu, self.g), self.u, mu, torch.isfinite(gx)
        obs = bank.obs(x)
        face = bank.faces[None, :, :]
        bounds = torch.where(face > 0, hi[:, None, :], lo[:, None, :])
        rhs = torch.where(face != 0, obs[:, None, :] - bounds, 0.)
        y = (bank.inverse @ rhs.unsqueeze(-1)).squeeze(-1)
        mu = torch.zeros_like(self.schur)
        tol = PROJECTION_TOL
        if floor is not None:
            lack = floor[:, None] - gx[:, None] + (y * self.u[:, None, :]).sum(2)
            # Dependent normals have a representation on a smaller independent
            # face. Never regularize the original constraints to force a solve.
            mu = torch.where(self.schur > 1e-13, lack.clamp_min(0.) / self.schur, 0.)
            y = y + mu[:, :, None] * self.wu
        valid = (face*y >= -1e-11).all(2)
        y = face * (face*y).clamp_min(0.)
        after = obs[:, None, :] - y @ bank.gram + mu[:, :, None] * self.u[:, None, :]
        valid &= ((after >= lo[:, None, :]-tol) & (after <= hi[:, None, :]+tol)).all(2)
        valid &= ((face == 0) | ((after-bounds).abs() <= tol)).all(2)
        if floor is not None:
            slack = gx[:, None] - (self.u[:, None, :]*y).sum(2) + mu*self.gg[:, None] - floor[:, None]
            valid &= (slack >= -tol) & ((mu == 0) | (slack.abs() <= tol))
        ids = valid.long().argmax(1)
        row = torch.arange(len(x), device=x.device)
        y, mu = y[row, ids], mu[row, ids]
        result = x - bank.lift(y) + scale(mu, self.g)
        # Re-evaluate the selected face using the factors in the original
        # space, including when -g is almost in the span of the bank.
        read = bank.obs(result)
        ok = valid.any(1) & ((read >= lo-tol) & (read <= hi+tol)).all(1)
        ok &= ((y == 0) | ((read - torch.where(y > 0, hi, lo)).abs() <= tol)).all(1)
        if floor is not None:
            slack = dot(result, self.g)-floor
            ok &= (slack >= -tol) & ((mu == 0) | (slack.abs() <= tol))
        return result, y, mu, ok

    def evaluate(self, x):
        """Return feasibility diagnostics, a valid dual bound, and a search chord."""
        gram = x @ x.mT
        h = x + scale(self.beta, gram @ x) - self.g
        point, y, mu, ok = self.project(x-h, self.lo, self.hi, self.floor)
        residual = h - scale(mu, self.g)
        if self.bank.k:
            residual = residual + self.bank.lift(y)
        work = dot(self.g, x)
        obs = self.bank.obs(x)
        slack = (y * (torch.where(y < 0, self.lo, self.hi) - obs)).sum(1)
        error = .5*dot(residual, residual) + slack + mu*(work-self.floor)
        f = .5*dot(x, x) + .25*self.beta*dot(gram, gram) - work
        ok &= torch.isfinite(error) & torch.isfinite(f) & (error >= -1e-9)
        return f, error.clamp_min(0.), ok, point-x, h, gram, y, mu

    def solve(self, *, rel=.005, absolute=1e-8, limit=32, once=False):
        x = self.anchor
        counts = torch.zeros_like(self.gg, dtype=torch.long)
        valid = self.valid.clone()
        done = torch.zeros_like(valid)
        for iteration in range(limit+1):
            f, error, ok, d, h, gram, _, _ = self.evaluate(x)
            valid &= done | ok
            done |= (error <= absolute + rel*(-f).clamp_min(0.)) & (dot(x, x) <= 1+2e-12)
            if once and iteration == 1:
                break
            if bool((done | ~valid).all()) or iteration == limit:
                break
            proposed = chord(x, d, h, gram, self.beta)
            moving = ~done & valid
            x = torch.where(moving[:, None, None], proposed, x)
            counts += moving.long()
        if not once:
            valid &= done
        if not bool(valid.all()):
            bad = (~valid).nonzero().flatten().tolist()
            raise ArithmeticError(f"projection or iteration limit, rows {bad}, bounds {error[~valid].tolist()}")
        return x, counts

    def legacy_step(self):
        """Aligned H0L/H1L controls use v226's two rays and one chord."""
        from matrix_trajectory_v226.optimizer import solve
        bank = self.bank

        class Adapter:
            def __init__(self):
                self.inv = bank.inv

            def obs(self, x):
                return bank.obs(x).unsqueeze(-1)

            def lift(self, y):
                return bank.lift(y.squeeze(-1))

        x, _, _ = solve(self.g, Adapter() if bank.k else None,
                        self.lo.unsqueeze(-1), self.hi.unsqueeze(-1), 1., A0)
        return x, torch.ones_like(self.gg, dtype=torch.long)


def propose(weights, grad, bank, multiplier, rule, target=None):
    """Simulate the rounded write and check it before mutating any live tensor."""
    b, m, n = weights.shape
    g = -grad.double()
    raw_norm = torch.linalg.vector_norm(g, dim=(1, 2))
    g = g / torch.where(raw_norm > 0, raw_norm, 1.)[:, None, None]
    size = .0004 * math.sqrt(m*n) * multiplier / A0
    if not math.isfinite(size) or size < 0:
        raise ValueError("invalid step size")
    legacy = rule in ("H0L", "H1L")
    measured_only = legacy or rule == "Once" or target is not None
    tau = .95 if rule in ("Full", "Free", "Match", "Path") else 0.
    # With a zero schedule, still observe the normalized raw gradient.
    active_g = g if size else torch.zeros_like(g)
    s = size or 1.
    problem = Problem(active_g, bank, s, tau)
    if legacy:
        x, iterations = problem.legacy_step()
    else:
        x, iterations = problem.solve(once=rule == "Once")
    if target is not None:
        if rule != "Match" or bank.k or target.shape != (b,):
            raise ValueError("only the scalar length control may read length targets")
        lengths = torch.linalg.vector_norm(x, dim=(1, 2))
        if not bool(((target >= 0) & torch.isfinite(target) & ((target == 0) | (lengths > 0))).all()):
            raise ArithmeticError("unmatchable length")
        x = scale(target / (s * torch.where(lengths > 0, lengths, 1.)), x)
    accepted = torch.zeros_like(raw_norm, dtype=torch.bool)
    original = weights.double()
    stored = weights
    used_pad = torch.zeros_like(raw_norm)
    for pad in ((0., 5e-6, 5e-5) if bank.k else (0.,)):
        trial, projected = x, problem.valid
        if pad:
            margin = (.125 * (problem.hi-problem.lo)).clamp_max(pad)
            trial, _, _, projected = problem.project(x, problem.lo+margin, problem.hi-margin)
        rounded = (original + size*trial).to(weights.dtype)
        proposed = torch.where(accepted[:, None, None], stored, rounded)
        delta = proposed.double() - original
        actual = delta / s
        work = dot(g, actual)
        length = torch.linalg.vector_norm(delta, dim=(1, 2))
        f, error, ok, _, _, _, y, mu = problem.evaluate(actual)
        obs = bank.obs(actual)
        readout = bank.obs(delta)
        z = bank.z + readout
        q = None if bank.q is None else bank.q + readout.square()
        valid = (accepted | projected) & ok & torch.isfinite(raw_norm)
        valid &= ((z.abs() <= bank.radius) & (obs >= problem.lo) & (obs <= problem.hi)).all(1)
        if q is not None:
            valid &= (z.square()-q <= .5*bank.radius.square()).all(1)
        valid &= (length <= size) & (work >= 0) & ((raw_norm > 0) | (length == 0))
        limit = 1e-8 + .005*(-f).clamp_min(0.)
        certified = (f <= 0) & (error <= limit) & (work >= problem.floor)
        if not measured_only:
            valid &= certified
        if target is not None:
            match_error = (length-target).abs()/s
            valid &= match_error <= 1e-4
        else:
            match_error = problem.zero
        used_pad = torch.where(~accepted & valid, pad, used_pad)
        stored, accepted = proposed, valid
        if bool(accepted.all()):
            break
    if not bool(accepted.all()):
        bad = ~accepted
        detail = torch.stack((length/s, work, problem.floor, f, error, match_error), 1)
        raise ArithmeticError(
            f"no valid rounded write at rows {bad.nonzero().flatten().tolist()} "
            f"(norm, work, floor, objective, error, length error) {detail[bad].tolist()}"
        )
    metrics = dict(
        length=length, gradient_norm=raw_norm, gradient_work=raw_norm*dot(g, delta),
        relative_length=length/s, work=work, reference=problem.reference,
        floor=problem.floor, floor_multiplier=mu, objective=f, bound=error,
        tolerance=limit, certified=certified.double(), iterations=iterations.double(),
        zero_gradient=(raw_norm == 0).double(), adjusted=(used_pad > 0).double(),
        padding=used_pad, active_rows=(y != 0).sum(1).double(),
        clipped_ray=problem.clipped.double(), length_error=match_error,
        saturation=(z.abs()/bank.radius).amax(1) if bank.k else problem.zero,
        blocked=problem.zero_face.double(),
    )
    return stored, g, delta, z, q, metrics
