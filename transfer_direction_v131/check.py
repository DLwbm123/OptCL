"""Independent primal solves and algebraic tests, no real data."""
import torch
import numpy as np
from scipy.optimize import minimize
from projection import unit,normalized,project,construct

torch.manual_seed(131)
worst=0.
for j in range(96):
    normal=unit(torch.randn(12,dtype=torch.float64))
    b=unit(torch.randn_like(normal))
    g=normalized(torch.randn(4,12,dtype=torch.float64))
    if j%4==0:
        g[0]=g[2]
    if j%4==1:
        g[1]=-g[0]
    p,proof=project(b,g,normal)
    a,h,v=normal.numpy(),g.numpy(),b.numpy()
    ref=minimize(lambda x: np.sum((x-v)**2),np.zeros_like(v),jac=lambda x:2*(x-v),
                 constraints=[{"type":"ineq","fun":lambda x:-h@x,"jac":lambda x:-h},
                              {"type":"eq","fun":lambda x:a@x,"jac":lambda x:a}],
                 method="SLSQP",options={"ftol":1e-11,"maxiter":500})
    assert ref.success,ref.message
    worst=max(worst,float(np.linalg.norm(ref.x-p.numpy())))
assert worst<1e-6
for j in range(20):
    params=tuple(torch.randn(16) for _ in range(5))
    start,stop,grad=torch.randn(3,80)
    if j%2==0:
        stop[:16]=start[:16]
    h,e=normalized(torch.randn(8,80)).chunk(2)
    a,m,log,z=construct(params,48,stop,start,h,e,grad,dict(rollback=.25,probe_ratio=.125))
    assert torch.allclose(a[:48],stop[:48]-.25*(stop-start)[:48])
    assert float((h@m["direction"]).max())<1e-5
    assert float((h@m["fixed"]).max())<1e-5
    assert all(v.isfinite().all() for v in (*m.values(),*z.values()))
print("96 primal projections, 20 metric tests, worst distance",worst)
