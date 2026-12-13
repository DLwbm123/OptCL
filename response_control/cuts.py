"""Projection of block fractions, using a feasible endpoint for every local cut."""
import numpy as np
from scipy.optimize import minimize, nnls, lsq_linear


def metric(path):
    """Average two finite-path response Grams, then add an isotropic movement cost."""
    path = np.asarray(path, dtype=np.float64)
    assert path.ndim == 3 and path.shape[0] == 2 and path.shape[1] == path.shape[2]
    gram = path.mean(0)
    return np.eye(len(gram))/len(gram) + gram / max(float(np.trace(gram)), 1.e-30)


def plane(M, x, gradient, deficit, improvement, tangent=False):
    """Smallest dual-norm modification making the proposal obey the selected rule."""
    s = 1.-x
    v = M@s
    assert 0 < deficit <= improvement+1.e-11 and s@v > 0
    add = max(0., deficit-gradient@s) if tangent else improvement-gradient@s
    g = gradient+(add/(s@v))*v
    intercept = float(g@x+deficit)
    norm = np.linalg.norm(g)
    if not np.isfinite(norm) or norm < 1.e-15:
        raise ArithmeticError("degenerate cut")
    return g/norm, intercept/norm, dict(
        mismatch=float(abs(g@s-improvement)/max(improvement, 1.e-15)),
        tangent_excluded=bool(gradient@s < deficit),
        correction=float(abs(add)/improvement),
        minimum=float(deficit**2/(g@np.linalg.solve(M,g))))


def project(M, cuts):
    """Return the primal minimizer and independent dual and scalar certificates."""
    n = len(M)
    eye = np.eye(n)
    A, b = zip(*cuts)
    C = np.vstack((A, eye, -eye))
    d = np.r_[np.asarray(b), np.zeros(n), -np.ones(n)]
    one = np.ones(n)
    if (C@one-d).min() < -1.e-8:
        raise ArithmeticError("known feasible endpoint was excluded")
    # For a common scalar, only cuts with a positive intercept impose a lower bound.
    pos = d > 0
    if not (C[pos].sum(1) > 0.).all():
        raise ArithmeticError("no radial feasible point")
    radius = min(1., max([0., *(d[pos]/C[pos].sum(1))]))
    radial = radius*one
    if (C@radial-d).min() < -1.e-8:
        raise ArithmeticError("incorrect scalar lower endpoint")

    def grad(x):
        return M@x
    def obj(x):
        return float(.5*x@grad(x))

    # Use an independent nonnegative least-squares problem for a dual lower bound.
    fallback_count = 0
    def verify(x):
        nonlocal fallback_count
        x = np.clip(x, 0., 1.)
        slack = C@x-d
        best = 0.
        for tol in (2.e-7, 2.e-9, 2.e-11):
            active = slack < tol
            if not active.any():
                continue
            sub = C[active]
            try:
                lam, _ = nnls(sub.T, grad(x), maxiter=1000)
            except RuntimeError as exc:
                if "Maximum number of iterations" not in str(exc):
                    raise
                # An active set can cycle on redundant tight constraints. Solve
                # the very same nonnegative LS problem by a bounded active set.
                # Any nonnegative vector certifies a lower bound. Keep all the
                # original feasibility, dual gap and separation checks below.
                alt = lsq_linear(sub.T, grad(x), bounds=(0., np.inf), method="bvls",
                                 tol=1.e-13, max_iter=1000)
                if not np.isfinite(alt.x).all():
                    raise ArithmeticError("invalid dual coefficients") from exc
                lam = np.maximum(alt.x, 0.)
                fallback_count += 1
            dual = sub.T@lam
            best = max(best, float(lam@d[active]-.5*dual@np.linalg.solve(M,dual)))
        upper = obj(x)
        diag = dict(infeasible=max(0., float(-slack.min())), dual_gap=abs(upper-best),
                    energy=2*upper, scalar=radius, separation=2*(obj(radial)-upper))
        if fallback_count:
            diag["dual_fallbacks"] = fallback_count
        return x,diag

    for start in (one, radial):
        answer = minimize(obj, start, jac=grad, method="SLSQP",
                          constraints=[dict(type="ineq",fun=lambda x: C@x-d,jac=lambda x:C)],
                          options=dict(ftol=2.e-13, maxiter=300))
        # SLSQP typically finds the right face more accurately than the point on it.
        # Polish in whitened coordinates, retaining only an independently certified result.
        face=C@answer.x-d < 1.e-9
        if face.any():
            L=np.linalg.cholesky(M)
            data=np.linalg.solve(L,C[face].T).T
            u=np.linalg.lstsq(data,d[face],rcond=1.e-12)[0]
            refined=np.linalg.solve(L.T,u)
            if (C@refined-d).min() >= -1.e-10 and np.max(refined)<=1.+1.e-10:
                trial,rep=verify(refined)
                if rep["infeasible"]<1.e-9 and rep["dual_gap"]<1.e-10 and rep["separation"]>=-1.e-9:
                    return trial,rep
        x,info = verify(answer.x)
        if (info["infeasible"] < 1.e-8 and info["dual_gap"] < 1.e-7
                and info["separation"] >= -2.e-7):
            return x,info
    raise ArithmeticError(("projection failed verification", info, answer.message))
