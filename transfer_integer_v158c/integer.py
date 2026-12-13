"""Reopen low-cost and high-leverage coordinates around a relaxed basic solution."""
import warnings
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds,LinearConstraint,milp
from allocation import utility,values


def refine(g,allowed,h,limits,prob,support,incumbent,bound,config):
    n=allowed.shape[0]
    best=incumbent.copy()
    lower=float(utility(values(g,best)))
    info={"pre_objective":lower,"attempts":[]}
    goal=config["refine_tolerance"]
    if bound-lower<=goal:
        return best,info
    row=np.arange(n)
    x=prob.argmax(1)
    anchor=values(g,x)
    active=np.flatnonzero(prob.max(1)<1.-config["vertex_tol"])
    alt=allowed.copy()
    alt[row,x]=False
    plane,action=np.where(alt)
    if not len(plane):
        return best,info
    d=g[:,plane,action]-g[:,plane,x[plane]]
    support_max=np.where(allowed,support,-np.inf).max(1)
    loss=np.maximum(0.,support_max[plane]-support[plane,action])
    dims=np.union1d(np.arange(5),h)
    leverage=np.max(np.abs(d[dims]),axis=0)
    cheap=np.argsort(loss,kind="stable")
    ratio=np.argsort(loss/np.maximum(leverage,1.e-20),kind="stable")
    strongest=[np.argsort(-np.abs(d[i]),kind="stable") for i in h]
    for size in config["neighborhoods"]:
        if bound-lower<=goal:
            break
        chosen=np.unique(np.concatenate([active,plane[cheap[:size]],plane[ratio[:size]],
                                          *[plane[o[:size//4]] for o in strongest]]))
        ix=np.flatnonzero(np.isin(plane,chosen))
        change=d[:,ix]
        ids=np.searchsorted(chosen,plane[ix])
        q=len(ix)
        # One binary variable per alternative. If all are zero the plane stays at x.
        caps=sparse.csr_matrix((np.ones(q),(ids,np.arange(q))),shape=(len(chosen),q+4))
        piece=np.eye(4)[[0,0,1,2,3]]
        linear=np.r_[np.c_[-change[:5],piece],np.c_[-change[h],np.zeros((len(h),4))]]
        # A tiny numerical buffer is used only for the local search. The full LP bound is untouched.
        margin=np.where(np.abs(change[h]).max(1)>1.e-11,1.e-10,0.)
        rhs=np.r_[anchor[:5],anchor[h]-limits-margin]
        scale=1.e5
        matrix=sparse.vstack((sparse.csr_matrix(scale*linear),caps),format="csc")
        constraints=LinearConstraint(matrix,-np.inf,np.r_[rhs*scale,np.ones(len(chosen))])
        obj=np.r_[np.zeros(q),-np.ones(4)]
        variables=Bounds(np.r_[np.zeros(q),np.full(4,-np.inf)],
                         np.r_[np.ones(q),np.inf,np.zeros(3)])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",category=RuntimeWarning,message="Unrecognized options.*")
            res=milp(obj,integrality=np.r_[np.ones(q),np.zeros(4)],bounds=variables,
                     constraints=constraints,options={"node_limit":config["nodes"],"threads":1,
                         "time_limit":config["solve_limit_s"],"mip_rel_gap":1.e-5,
                         "mip_feasibility_tolerance":1.e-8})
        log=dict(size=size,planes=len(chosen),status=int(res.status),
                 nodes=int(getattr(res,"mip_node_count",0) or 0),feasible=False,improved=False)
        info["attempts"].append(log)
        if res.x is None or not np.isfinite(res.x).all():
            continue
        swaps=ix[res.x[:q]>.5]
        if len(set(plane[swaps]))!=len(swaps):
            continue
        candidate=x.copy()
        candidate[plane[swaps]]=action[swaps]
        score=values(g,candidate)
        if not (score[h]>=limits).all() or not allowed[row,candidate].all():
            continue
        log["feasible"]=True
        log["objective"]=float(utility(score))
        if log["objective"]>lower+1.e-13:
            best,lower=candidate,log["objective"]
            log["improved"]=True
    return best,info
