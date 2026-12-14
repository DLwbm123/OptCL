"""Conditional max-min solution on a product of skew Frobenius balls."""
import numpy as np
import torch
from scipy.optimize import minimize
from torch.nn import functional as F

OLD=("pressure","teacher")
CORE=(*OLD,"within","outside")


def odds(z,y,new):
    """Negative log odds of the true output against each disjoint set of rivals."""
    z=z.float() if z.dtype in (torch.float16,torch.bfloat16) else z
    inside=z.index_select(1,new)
    mask=(y[:,None]==new[None,:])
    assert mask.sum(1).eq(1).all() and len(new)>1 and len(new)<z.shape[1]
    target=z.gather(1,y[:,None]).flatten()
    other=inside.masked_fill(mask,-torch.inf).logsumexp(1)-target
    outer=z.index_fill(1,new,-torch.inf).logsumexp(1)-target
    return torch.stack((other,outer),dim=1)


def regret(z,y,new,reference=None):
    d=odds(z,y,new)
    if reference is not None:
        assert not reference.requires_grad and reference.shape==d.shape
        d=d-reference
    return F.softplus(d)


def normalize(terms):
    x=torch.stack(list(terms.values()))
    cap=x.flatten(2).norm(dim=2).sum(1)
    return x/cap.clamp_min(1.e-30)[:,None,None,None],cap


def support(x,count,floors):
    """Indices before count form the simplex. The remaining multipliers are nonnegative."""
    data=x.flatten(2).transpose(0,1)
    gram=torch.bmm(data,data.transpose(1,2)).cpu().numpy()
    n=len(x)
    rhs=np.r_[np.zeros(count),floors]
    eq=np.r_[np.ones(count),np.zeros(n-count)]
    def f(v):
        parts=np.einsum("bij,j->bi",gram,v)
        length=np.sqrt(np.maximum(parts@v,0.)+1.e-32)
        return length.sum()-rhs@v,(parts/length[:,None]).sum(0)-rhs
    start=np.r_[np.ones(count)/count,np.full(n-count,1./count)]
    ans=minimize(f,start,jac=True,method="SLSQP",bounds=[(0.,1.)]*count+[(0.,None)]*(n-count),
                 constraints=dict(type="eq",fun=lambda v:eq@v-1.,jac=lambda v:eq),
                 options=dict(ftol=1.e-13,maxiter=120))
    if not np.isfinite(ans.x).all():
        return None
    weights=np.maximum(0.,ans.x)
    if weights[:count].sum()<=1.e-20:
        return None
    weights[:count]/=weights[:count].sum()
    u=(x*torch.as_tensor(weights,device=x.device)[:,None,None,None]).sum(0)
    norms=u.flatten(1).norm(dim=1)
    k=u/norms.clamp_min(1.e-25)[:,None,None]
    achieved=(x*k).flatten(1).sum(1).cpu().numpy()
    lower=float(achieved[:count].min())
    upper=float(norms.sum())-float(rhs@weights)
    if not np.isfinite([lower,upper]).all():
        return None
    return k,weights,achieved,lower,upper,bool(ans.success)


def select(terms,mode,pilot,common,cfg):
    k0,p=pilot
    info=dict(fallback=False,reason="",constrained=False,
              pilot={name:p["derivative"][name] for name in OLD},trial=None)
    def original(reason):
        info.update(fallback=True,reason=reason,selected=info["pilot"])
        return k0,p,info
    if mode in ("plain","two"):
        info["selected"]=info["pilot"]
        return k0,p,info
    if mode=="pool":
        k,proof=common(terms)
        info["selected"]={name:proof["derivative"][name] for name in OLD}
        return k,proof,info
    info["constrained"]=True
    if p["lower"]<=0:
        return original("flat_pilot")
    new=[s for s in terms if s not in OLD]
    names=new+list(OLD)
    x,cap=normalize({s:terms[s] for s in names})
    if float(cap.min())<=1.e-30:
        return original("flat")
    target=np.array([p["derivative"][s] for s in OLD])
    record=support(x,len(new),target)
    if record is None:
        return original("nonfinite")
    k,w,actual,lo,hi,success=record
    diff=float(np.min(actual[len(new):]-target))
    info["trial"]=dict(slack=diff,lower=lo,upper=hi,success=success)
    if diff < -cfg["cert_tolerance"]:
        return original("floor")
    if abs(hi-lo)>cfg["dual_tolerance"]:
        return original("gap")
    if min(actual)<=0:
        return original("sign")
    assert k.flatten(1).norm(dim=1).max()<=1.+1.e-9
    gains=dict(zip(names,actual.tolist()))
    info["selected"]={s:gains[s] for s in OLD}
    return k,dict(lower=lo,upper=hi,gap=hi-lo,solver_success=success,
                  weight=dict(zip(names,w.tolist())),derivative=gains,
                  scale=dict(zip(names,cap.tolist()))),info
