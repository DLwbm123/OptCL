"""Small dual of an epigraph problem with uncertain signed response gradients."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class Solution:
    weights: np.ndarray
    radius: float
    scale: float
    gap: float
    residual: float
    bound: float


def solve(gram, offset, error, length):
    """Return u = -P H.T @ weights. Inputs are a k x k projected Gram and k-vectors.

    All offsets are in displacement units. The uncertainty norm is charged
    for the correction, including if a very old response already has a debt.
    """
    b = np.asarray(offset,dtype=np.float64)
    e = np.asarray(error,dtype=np.float64)
    q = np.asarray(gram,dtype=np.float64)
    if b.ndim!=1 or e.shape!=b.shape or q.shape!=(len(b),len(b)):
        raise ValueError("inconsistent dimensions")
    if (not all(np.isfinite(z).all() for z in (q,b,e,length)) or length<0 or np.any(e<0)):
        raise ValueError("invalid budget or moments")
    if not len(b) or length==0 or b.max()<=0:
        return Solution(np.zeros_like(b),0.,0.,0.,0.,float(max(0.,b.max(initial=0))))
    peak = float(b.max())
    unit = min(float(length),peak)
    y = b/peak
    # Cancellation in a nearly parallel protected direction can leave small negative eigenvalues.
    w,v = np.linalg.eigh((q+q.T)*.5)
    if w[0] < -2.e-5*max(1.,w[-1]):
        raise ValueError("projected Gram is indefinite")
    q = np.einsum("ik,k,jk->ij",v,w.clip(min=0),v)
    if not np.isfinite(q).all():
        raise ArithmeticError("invalid PSD reconstruction")

    def evaluate(lam):
        h = q @ lam
        norm = np.sqrt(max(0.,float(lam@h)))
        mag = max(0.,norm-float(e@lam))
        weight = mag/norm if norm>0 else 0.
        total = float(lam.sum())
        score = y-weight*h+mag*e
        f = .5*(total*total+mag*mag)-y@lam
        grad = total-score
        r = max(0.,float(score.max()))
        gap = .5*(mag*mag+r*r)+f
        return f,grad,weight,r,mag,gap

    def fun(lam):
        return evaluate(lam)[:2]

    x = np.zeros_like(y)
    i = int(np.argmax(y))
    x[i] = 1/(1+max(0.,np.sqrt(q[i,i])-e[i])**2)
    if len(b)>1 and evaluate(x)[-1]>1.e-12:
        ans = minimize(fun,x,jac=True,method="L-BFGS-B",bounds=[(0.,None)]*len(x),
                       options=dict(ftol=1.e-15,gtol=1.e-12,maxiter=200,maxls=40))
        x = ans.x.clip(min=0.)
    _,_,mult,r,mag,gap = evaluate(x)
    if gap>2.e-8:
        # Refine the active set with a different solver in the rare nearly singular case.
        ans = minimize(fun,x,jac=True,method="SLSQP",bounds=[(0.,None)]*len(x),
                       options=dict(ftol=1.e-14,maxiter=500))
        if evaluate(ans.x.clip(min=0.))[-1] < gap:
            x = ans.x.clip(min=0.)
            _,_,mult,r,mag,gap = evaluate(x)
    if not (-1.e-8<=gap<=2.e-6 and mag<=.50001 and r<=1.00001):
        raise ArithmeticError(f"dual certification failed, relative gap {gap:g}")
    return Solution(unit*mult*x,unit*mag,unit/peak,abs(float(gap)),unit*r,peak-unit+unit*r)
