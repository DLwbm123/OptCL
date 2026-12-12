from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from types import SimpleNamespace
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from response_optimizer.frontier import robust,risks
from response_optimizer.temporal import balance
from response_optimizer.step import factor


def check():
    rng = np.random.default_rng(332)
    errors = []
    gaps = []
    for i in range(80):
        u,v = rng.normal(size=(2,3,6))
        if i%5==1:
            u[:]=0.
        if i%5==2:
            v[:]=0.
        if i%5==3:
            v=u.copy()
        if i%5==4:
            u[:,1:]=v[:,1:]=0.
        k,h = u@u.T,v@v.T
        a,log = robust(k,h)
        def feasible(x):
            r = 1.-x[:3]
            return [x[3]-r@k@r,x[3]-x[:3]@h@x[:3]]
        ref = minimize(lambda x:x[3],[.5,.5,.5,10.],bounds=[(0,1)]*3+[(0,None)],
                       constraints=dict(type="ineq",fun=feasible),method="SLSQP",
                       options=dict(ftol=1.e-11,maxiter=500))
        assert min(feasible(ref.x))>-1.e-6
        assert 0.<=min(a)<=max(a)<=1.
        assert log["value"]<=log["ray_risk"]+1.e-10
        errors.append(abs(ref.fun-log["value"]))
        gaps.append(log["duality_gap"])
    print("80 minimax checks. Worst objective difference and scaled gap",max(errors),max(gaps))
    assert max(errors)<1.e-6
    torch.manual_seed(391)
    x = torch.randn(100,32,dtype=torch.float64)
    _,design,reg,system = factor(x)
    ctl = SimpleNamespace(x=x,design=design,reg=reg,factor=torch.linalg.cholesky(system))
    points = [x,torch.randn_like(x),torch.randn_like(x),torch.randn_like(x)]
    fc = torch.randn(50,32,dtype=torch.float64)
    a = [.2,.5,.7]
    k,h = risks(points,a,fc,ctl)
    r = balance([y-x for x,y in zip(points,points[1:])],a,fc,ctl)
    np.testing.assert_allclose([k.sum(),h.sum()],[r["A"],r["B"]],rtol=1.e-11)


if __name__=="__main__":
    check()
