"""One LP over finite rotations. Only fractional planes need a discrete rounding decision."""
from itertools import product
import warnings

import numpy as np
from scipy import sparse
from scipy.optimize import linprog,OptimizeWarning


def values(scores,action):
    return scores[:,np.arange(len(action)),action].sum(1)


def utility(y):
    return np.minimum(y[0],y[1])+np.minimum(y[2:5],0.).sum(axis=0)


def allocate(scores,allowed,reference,floors,config,warm=(),refine=None):
    """Rows 0..4 are T,N,M,I,R. The rest can be used for auxiliary linear floors."""
    g=np.asarray(scores,dtype=np.float64)
    k,n,m=g.shape
    assert k>=5 and np.isfinite(g).all() and allowed.shape==(n,m)
    row=np.arange(n)
    assert allowed[row,reference].all() and 0 in floors and 1 in floors
    h=np.array(sorted(floors),dtype=int)
    limits=np.array([floors[i] for i in h],dtype=np.float64)
    anchor=g[:,row,reference]
    before=anchor.sum(1)
    assert (before[h]>=limits-1.e-11).all()
    # The probability of the reference option on a plane is implicit.
    extra=allowed.copy()
    extra[row,reference]=False
    plane,option=np.where(extra)
    d=g[:,plane,option]-anchor[:,plane]
    q=len(plane)
    # Auxiliary variables (common gain, three nonpositive contributions).
    block=np.eye(4)[[0,0,1,2,3]]
    rhs=np.r_[before[:5],before[h]-limits]
    rows=np.r_[np.c_[-d[:5],block],np.c_[-d[h],np.zeros((len(h),4))]]
    matrix=sparse.csr_matrix(rows)
    # Omit rows with just one alternative, already limited by variable bounds.
    multi=np.flatnonzero(extra.sum(1)>1)
    if len(multi):
        loc=np.full(n,-1,dtype=int)
        loc[multi]=np.arange(len(multi))
        take=np.flatnonzero(loc[plane]>=0)
        cap=sparse.csr_matrix((np.ones(len(take)),(loc[plane[take]],take)),shape=(len(multi),q+4))
        matrix=sparse.vstack([matrix,cap],format="csc")
        rhs=np.r_[rhs,np.ones(len(multi))]
    tol=config["tol"]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options.*")
        lp=linprog(np.r_[np.zeros(q),-np.ones(4)],A_ub=matrix,b_ub=rhs,
                   bounds=[(0.,1.)]*q+[(None,None)]+[(None,0.)]*3,
                   method="highs-ds",options={"threads":1,"primal_feasibility_tolerance":tol,
                                              "dual_feasibility_tolerance":tol})
    assert lp.success,lp.message
    # Recompute the support function on the original gains, even if the LP discarded tiny entries.
    multipliers=np.maximum(-lp.ineqlin.marginals[:5+len(h)],0.)
    weight=np.zeros(k)
    weight[:2]=multipliers[:2]/multipliers[:2].sum()
    weight[2:5]=np.minimum(multipliers[2:5],1.)
    price=multipliers[5:]
    weight[h]+=price
    support=np.einsum("k,kij->ij",weight,g)
    bound=float(np.where(allowed,support,-np.inf).max(1).sum()-price@limits)
    prob=np.zeros((n,m))
    prob[plane,option]=lp.x[:q]
    prob[row,reference]=1.-prob.sum(1)
    assert prob.min()>=-1.e-6
    partial=np.flatnonzero(prob.max(1)<1.-config["vertex_tol"])
    x=prob.argmax(1)
    # Pool is a feasible incumbent even when the fractional solution is hard to round.
    best=reference.copy()
    lower=float(utility(before))
    source="reference"
    def consider(a,why):
        nonlocal best,lower,source
        if not allowed[row,a].all():
            return
        y=values(g,a)
        if (y[h]>=limits).all() and float(utility(y))>lower+1.e-13:
            best,lower,source=a.copy(),float(utility(y)),why
    for a in warm:
        consider(a,"incumbent")
    overflow=bool(len(partial)>config["enumerate_at_most"])
    feasible=count=0
    if not overflow:
        if len(partial):
            choices=np.asarray(list(product(*(np.flatnonzero(allowed[j]) for j in partial))),dtype=int)
            count=len(choices)
            y=values(g,x)-g[:,partial,x[partial]].sum(1)
            trial=y[:,None]+g[:,partial[None,:],choices].sum(2)
            ok=(trial[h]>=limits[:,None]-1.e-13).all(0)
            feasible=int(ok.sum())
            if feasible:
                for pick in np.argsort(np.where(ok,-utility(trial),np.inf),kind="stable")[:feasible]:
                    if utility(trial[:,pick])<=lower+1.e-13:
                        break
                    candidate=x.copy()
                    candidate[partial]=choices[pick]
                    consider(candidate,"vertex")
        else:
            count=1
            feasible=int((values(g,x)[h]>=limits).all())
            consider(x,"vertex")
    diagnostics={}
    if refine is not None:
        proposal,diagnostics=refine(g,allowed,h,limits,prob,support,best,bound,config)
        consider(proposal,"integer")
    assert lower<=bound+1.e-7 and allowed[row,best].all()
    return best,dict(lower=lower,upper=max(lower,bound),relaxation=float(-lp.fun),
        partial=len(partial),options=count,feasible=feasible,overflow=overflow,source=source,
        teacher_price=float(price[list(h).index(0)]),iterations=int(lp.nit),**diagnostics)
