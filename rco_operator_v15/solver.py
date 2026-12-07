"""Small convex quadratic programs, solved on the host in FP64."""
import itertools
import numpy as np
from scipy.optimize import minimize, root, brentq

TOL = 1e-10


def sym(a):
    return (a + a.T) / 2


def spectrum(a):
    return np.linalg.eigvalsh(sym(a))


def null_basis(k):
    d, v = np.linalg.eigh(sym(k))
    return v[:, d <= TOL * max(1., d.max())]


def bounded_dual(at, budget, radius=1.):
    """at returns primal minimizer, minus minimized Lagrangian (sans constants), costs."""
    limits = np.array([budget, radius**2 / 2])
    def calc(x):
        value, phi, costs = at(*x)
        return value, phi + x @ limits, limits - costs
    z = np.zeros(2)
    value, _, grad = calc(z)
    if np.all(grad >= -TOL):
        return value, z, 0.
    def fun(x):
        _, f, g = calc(x)
        return f, g
    fit = minimize(fun, z, jac=True, method='L-BFGS-B', bounds=[(0,None)]*2,
                   options=dict(ftol=1e-15, gtol=2e-12, maxiter=200, maxls=40))
    def check(x):
        value, _, grad = calc(x)
        res = np.max(np.abs(np.minimum(x, grad)))
        return value, x, res
    value, x, res = check(fit.x)
    if res <= TOL:
        return value, x, res
    for j in np.argsort(-fit.x):
        direction = np.eye(2)[j]
        if grad[j] >= 0:
            continue
        hi = max(1., 2*fit.x[j])
        for _ in range(80):
            if calc(hi*direction)[2][j] >= 0:
                break
            hi *= 2
        else:
            continue
        a = brentq(lambda a: calc(a*direction)[2][j], 0., hi, xtol=1e-13)
        trial = check(a*direction)
        if trial[-1] <= TOL:
            return trial
    # Positive parametrization avoids evaluating indefinite Hessians during polishing.
    def errors(y):
        return calc(np.exp(np.clip(y, -45, 45)))[2]
    trial = root(errors, np.log(np.maximum(fit.x, 1e-9)), options={'maxfev':200})
    value, x, res = check(np.exp(np.clip(trial.x,-45,45)))
    if res > TOL or not np.isfinite(res):
        raise ArithmeticError('dual residual outside tolerance')
    return value, x, res


def quadratic(linear, h, k, budget, old=None):
    """Rowwise distance/curvature, common constraints; permits a nonzero old gradient."""
    dim = k.shape[0]
    eye = np.eye(dim)
    if budget == 0 and (old is None or not np.any(old)):
        q = null_basis(k)
        if not q.shape[1]:
            return np.zeros_like(linear), np.zeros(2), 0.
        sub = quadratic(linear@q, q.T@h@q, q.T@k@q*0, 1.)
        return sub[0]@q.T, sub[1], sub[2]
    def at(lam, rho):
        rhs = linear if old is None else linear - lam*old
        mat = h + lam*k + rho*eye
        if mat.ndim == 2:
            value = np.linalg.solve(mat, rhs.T).T
        else:
            value = np.linalg.solve(mat, rhs[...,None])[...,0]
        risk = .5*np.sum((value@k)*value)
        if old is not None:
            risk += np.sum(old*value)
        return value, .5*np.sum(rhs*value), np.array([risk, .5*np.sum(value*value)])
    return bounded_dual(at, budget)


def operator(s, m, h, k, budget):
    # Whiten P on the left. The rowwise QCQP on X=M^(1/2)P has Euclidean norm.
    chol = np.linalg.cholesky(m)
    x, mult, residual = quadratic(np.linalg.solve(chol,s), h, k, budget)
    return np.linalg.solve(chol.T,x), mult, residual


def diagonal(s, m, h, k, u, budget):
    s, m, h, k = (u.T@a@u for a in (s,m,h,k))
    keep = np.ones(len(k), dtype=bool)
    if budget == 0:
        keep = np.diag(k) <= TOL*max(1.,spectrum(k).max())
    if not keep.any():
        return np.zeros_like(m),np.zeros(2),0.
    l = np.diag(s)[keep]
    cost, hist, length = [a[np.ix_(keep,keep)] for a in (m*h,m*k,np.diag(np.diag(m)))]
    def at(lam,rho):
        b = cost+lam*hist+rho*length
        a = np.linalg.solve(b,l)
        if np.min(a) < -1e-13:
            # Only four variables. Enumerate faces when unconstrained gains are negative.
            for count in range(len(l)):
                for idx in itertools.combinations(range(len(l)),count):
                    v=np.zeros_like(l)
                    if idx:
                        v[list(idx)] = np.linalg.solve(b[np.ix_(idx,idx)],l[list(idx)])
                    if np.min(v)>=-1e-13 and np.min(b@v-l)>=-1e-12:
                        break
                else:
                    continue
                a=v
                break
            else:
                raise ArithmeticError('nonnegative active set')
        return a,.5*l@a,np.array([.5*a@hist@a,.5*a@length@a])
    a, mult, residual = bounded_dual(at, budget if budget else 1.)
    return (u[:,keep]*a)@u[:,keep].T, mult, residual
