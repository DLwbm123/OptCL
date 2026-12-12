"""Independent checks using original metrics, ambient coordinates and rank ties."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0,str(Path(__file__).resolve().parent))
from minimax import Basis,Frontier,Moment,rank_coordinates,summarize


def direct(moment):
    return moment.floor*np.eye(moment.rows.shape[1])+moment.rows.T@moment.rows


def reference(h,c,old,new,price,rank=None):
    # A full input-space factorization for a single map, including every output row.
    delta = new-old
    h = h/np.sum((delta@h)*delta)
    c = c/np.sum((delta@c)*delta)
    k = price*h+(1.-price)*c
    y = np.linalg.solve(k,(price*old@h+(1.-price)*new@c).T).T
    if rank is not None:
        root = np.linalg.cholesky(k)
        u,_,_ = np.linalg.svd(y@root,full_matrices=False)
        y = u[:,:rank]@(u[:,:rank].T@y)
    return price*np.sum(((y-old)@h)*(y-old))+(1.-price)*np.sum(((y-new)@c)*(y-new))


def independent(rng,rank):
    d,p = rng.integers(6,18,size=2)
    old = Moment(rng.uniform(.05,.4),rng.normal(size=(rng.integers(1,6),d)))
    new = Moment(rng.uniform(.05,.4),rng.normal(size=(rng.integers(1,6),d)))
    k = Basis(old,new)
    if rank is None:
        a,b = rng.normal(size=(2,p,d))
        curve = Frontier(k.h[None],k.c[None],k.curve(b-a)[None])
        sol = curve.solve()
        y = a+k.apply(b-a,sol.mixing[0])
        assert sol.value < .250001
    else:
        l0,l1 = rng.normal(size=(2,p,rank))
        r0,r1 = rng.normal(size=(2,rank,d))
        a,b = l0@r0,l1@r1
        block,q,(x0,x1) = rank_coordinates(k,l0,r0,l1,r1)
        curve = Frontier.low_rank([block],rank)
        sol = curve.solve()
        mix = sol.mixing[0]
        free = x0+k.apply(x1-x0,np.r_[mix[:len(k.h)-1],mix[-1]])
        u = sol.frame[0]
        y = (q@u)@(u.T@free)
        assert np.linalg.matrix_rank(y)<=rank
    assert -.00000001 < sol.gap < 1e-6
    np.testing.assert_allclose([old.energy(y-a)/old.energy(b-a),new.energy(y-b)/new.energy(b-a)],
                               [sol.old,sol.new],rtol=1e-9,atol=1e-10)
    h,c = direct(old),direct(new)
    check = minimize_scalar(lambda price:-reference(h,c,a,b,price,rank),
                            method="bounded",bounds=(0.,1.),options={"xatol":1e-12})
    assert check.success and abs(sol.value+check.fun)<1e-6
    return abs(sol.value+check.fun)


def ties():
    # Two fixed endpoints have rank one. Truncation to a coordinate axis at the
    # equal-price tie leaks 5/8; the rotated solution costs 3/8.
    a,b = np.diag([1.,0.]),np.diag([0.,1.])
    problem = Frontier.low_rank([(np.ones(2),np.ones(2),a,b)],1)
    sol = problem.solve()
    assert sol.bridge
    np.testing.assert_allclose([sol.old,sol.new,sol.dual],[.375]*3,rtol=1e-7)
    assert np.isclose(problem.evaluate(.5).value,.625)
    assert np.isclose(problem.solve(relax=True).value,.25)
    return sol.gap


def batch(rng):
    stack = []
    for _ in range(12):
        stack.append((rng.uniform(.01,5,30),rng.uniform(.01,5,30),
                      rng.normal(size=(6,3))@rng.normal(size=(3,30)),
                      rng.normal(size=(6,3))@rng.normal(size=(3,30))))
    curve = Frontier.low_rank(stack,3)
    sol = curve.solve()
    ref = minimize_scalar(lambda p:-np.mean([reference(np.diag(h),np.diag(c),x,y,p,3)
                                              for h,c,x,y in stack]),bounds=(0,1),method="bounded")
    assert abs(sol.value+ref.fun)<1e-6
    return abs(sol.value+ref.fun)


if __name__ == "__main__":
    rng = np.random.default_rng(886190)
    raw = rng.normal(size=(120,7,32))
    moment = summarize(raw.mean(1),np.square(raw).sum(2).mean())
    np.testing.assert_allclose(np.trace(direct(moment)),np.square(raw).sum(2).mean())
    print(json.dumps(dict(dense_60=max(independent(rng,None) for _ in range(60)),
                          rank_120=max(independent(rng,1+(i%3)) for i in range(120)),
                          shared_price_12=batch(rng),rank_switch=ties()),indent=2))
