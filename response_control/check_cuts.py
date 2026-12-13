"""Compare the solver to exhaustive active sets and hand-computable linear models."""
from itertools import combinations
import numpy as np

from cuts import project, plane, metric


def direct(M, cuts):
    n=len(M)
    a,b=zip(*cuts)
    C=np.vstack((a,np.eye(n),-np.eye(n)))
    d=np.r_[b,np.zeros(n),-np.ones(n)]
    best = np.ones(n)
    for j in range(n+1):
        for ids in combinations(range(len(C)),j):
            ids=list(ids)
            if j:
                normal=C[ids]
                if np.linalg.matrix_rank(normal)<j:
                    continue
                # Direct primal KKT system on that face, with equality constraints.
                Q=np.block([[M,-normal.T],[normal,np.zeros((j,j))]])
                x=np.linalg.solve(Q,np.r_[np.zeros(n),d[ids]])[:n]
            else:
                x=np.zeros(n)
            if (C@x>=d-1e-9).all() and x@M@x<best@M@best:
                best=x
    return best


def check():
    rng=np.random.default_rng(34398)
    maximum=np.zeros(5)
    solves=0
    for n in (2,3,4):
        for repetition in range(12):
            rows=rng.standard_normal((2,n,2*n))
            M=metric(rows@rows.transpose(0,2,1))
            a=np.zeros(n)
            cuts=[]
            for step in range(5):
                grad=rng.standard_normal(n)
                deficit=rng.uniform(.1,2.)
                growth=rng.uniform(1.1,6.)*deficit
                v,r,d=plane(M,a,grad,deficit,growth)
                assert d["mismatch"]<1.e-11 and v@a<r<v.sum()
                cuts.append((v,r))
                b,q=project(M,cuts)
                x=direct(M,cuts)
                error=abs(x@M@x-b@M@b)
                move=(b-a)@M@(b-a)
                p=move-(b@M@b-a@M@a)
                lower=d["minimum"]-move
                maximum=np.maximum(maximum,[error,p,lower,q["infeasible"],q["dual_gap"]])
                assert q["separation"]>=-1.e-7
                a=b
                solves+=1
    print(solves,"independent projections, largest discrepancies",maximum)
    assert max(maximum)<1.e-6

    # A two-coordinate task requiring the first coordinate only.
    M=.5*np.eye(2)
    v,r,q=plane(M,np.zeros(2),np.array([1.,0.]),.5,1.)
    b,d=project(M,[(v,r)])
    assert np.allclose(b,[.5,0.]) and np.isclose(d["separation"],.125)
    # A tangent can exclude the proposal. The secant correction fixes feasibility.
    v,r,q=plane(M,np.zeros(2),np.array([-1.,-1.]),.5,1.)
    assert q["tangent_excluded"] and v.sum()>r
    # A calibrated cut may still discard a feasible point of a curved problem.
    v,r,_=plane(M,np.zeros(2),np.array([1.,0.]),.5,1.)
    x=np.array([.2,0.])
    phi=lambda a:a[0]+2.*np.sin(np.pi*a[0])**2
    assert phi(x)>.5*phi(np.ones(2)) and v@x<r
    print("scalar and infeasible tangent cases passed")


if __name__=="__main__":
    check()
    # v114 saw an iteration-limit error in the independent dual certificate.
    from unittest.mock import patch
    with patch("cuts.nnls",side_effect=RuntimeError("Maximum number of iterations reached.")):
        check()
        x,proof=project(np.eye(3),[(np.array([1.,0.,0.]),.5)]*8)
        assert np.allclose(x,[.5,0.,0.]) and proof["dual_gap"]<1.e-10
        assert proof["dual_fallbacks"]>=1
        print("independent fallback on repeated constraints passed")
