from pathlib import Path
import sys
import numpy as np
import torch
from scipy.optimize import minimize
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from response_optimizer.history import triangular,FACES,TIE


def check():
    assert sum(len(c) for c,r in FACES)==343
    rng = np.random.default_rng(530)
    errors = []
    for i in range(60):
        m = rng.normal(size=(6,12))
        if i%5==0:
            m[0] = m[1]
        if i%5==1:
            m[4:] = 0
        k = m@m.T
        a = rng.normal(size=(6,8))
        g = k+a@a.T
        if i%5==2:
            g = k
        if i%5==3:
            k[:] = g[:] = 0
        if i%5==4:
            g = k*3
        v,r = triangular(k,g)
        assert min(v)>=0 and max(v)<=1 and min(v[::2]-v[1::2])>=0
        assert r["loss"]<=r["base"]+1.e-9
        def value(x):
            return k.sum()+x@(g@x-2*k.sum(1))
        ref = minimize(value,np.full(6,.25),jac=lambda x:2*(g@x-k.sum(1)),bounds=[(0,1)]*6,
                       constraints=dict(type="ineq",fun=lambda x:x[::2]-x[1::2]),
                       method="SLSQP",options=dict(ftol=1.e-10,maxiter=400))
        assert ref.success or np.linalg.norm(ref.x-v)<1.e-5
        errors.append(abs(ref.fun-value(v)))
        assert abs(value(TIE@np.array(r["tied"]))-r["base"])<1.e-8
    assert max(errors)<1.e-6
    print("60 triangle products, worst absolute objective difference",max(errors))


if __name__=="__main__":
    check()
