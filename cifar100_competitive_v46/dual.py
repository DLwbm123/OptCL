"""Two convex quadratics over three blocks. Only the dual variable is searched."""
from itertools import product
import numpy as np


def value(q, a):
    matrix, linear = q
    return 1. + a @ (matrix @ a - 2*linear)


def minimize(q):
    matrix, linear = q
    dim = len(linear)
    # Check each active face. In the usual positive definite case, the
    # first point satisfying the KKT conditions is already a global optimum.
    best = np.zeros(dim)
    for spec in product((-1, 0, 1), repeat=dim):
        a = np.array(spec, dtype=float)
        free = a<0
        a[free] = 0.
        if free.any():
            m = matrix[np.ix_(free,free)]
            rhs = (linear-matrix@a)[free]
            try:
                a[free] = np.linalg.solve(m,rhs)
            except np.linalg.LinAlgError:
                a[free] = np.linalg.lstsq(m,rhs,rcond=1.e-12)[0]
        if min(a)<-1.e-10 or max(a)>1.+1.e-10:
            continue
        a = a.clip(0,1)
        grad = matrix@a-linear
        err = np.linalg.norm(a-(a-grad).clip(0,1))
        if err<1.e-10:
            return a
        if value(q,a)<value(q,best):
            best = a
    return best


def blend(first, second, p):
    return tuple((1.-p)*x+p*y for x,y in zip(first,second))


def solve(first, second, mode):
    a0 = minimize(first)
    if mode=="control" or second is None:
        return a0, dict(dual=0., gap=0., loss=value(first,a0))
    assert mode in ("guard","balanced")

    def violation(a):
        return value(second,a)-(1. if mode=="guard" else value(first,a))

    def report(a,p):
        v, w = value(first,a), value(second,a)
        q = blend(first,second,p)
        opt = minimize(q)
        dual = value(q,opt)
        if mode=="guard":
            # The constraint is second(a)-1 <= 0 and p=lambda/(1+lambda).
            assert w<=1.+1.e-8
            gap = v - (dual-p)/(1.-p) if p<1.-1.e-9 else None
        else:
            gap = max(v,w)-dual
        return a, dict(dual=p, gap=gap, loss=v)

    if violation(a0)<=0.:
        return report(a0,0.)
    lo, hi = 0.,1.
    right = minimize(second)
    if mode=="balanced" and violation(right)>=0:
        return report(right,1.)
    if mode=="guard" and violation(right)>0.:
        right = np.zeros_like(right)
    left = a0
    for _ in range(39):
        p = (lo+hi)/2
        a = minimize(blend(first, second, p))
        if violation(a)>0:
            lo, left = p,a
        else:
            hi, right = p,a
    if np.linalg.norm(left-right)>1.e-6 and violation(right)<0:
        # Multiple dual minimizers: interpolate on the optimal face.
        for _ in range(35):
            x = (left+right)/2
            if violation(x)>0:
                left = x
            else:
                right = x
    return report(right,hi)
