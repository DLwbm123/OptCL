"""Synthetic curvature and invariance checks. Does not load images."""
from types import SimpleNamespace
import torch
from geometry import np,process,summarize
from response_optimizer.qp import allocate
from response_optimizer.step import factor


def check():
    torch.manual_seed(832)
    torch.set_num_threads(1)
    trials = []
    for i in range(40):
        x = torch.randn(70,32)
        _,design,_,g = factor(x.double())
        budget = SimpleNamespace(x=x,design=design,factor=torch.linalg.cholesky(g))
        points = [x,torch.randn_like(x),torch.randn_like(x),torch.randn_like(x)]
        if i%4==0:
            points[2] = points[1]
        fc = torch.randn(10*(i%10+1),32)
        a,u,left = allocate(points,fc,budget,"memory")
        budget.trace_objective = True
        b,v,right = allocate(points,fc,budget,"memory")
        assert np.array_equal(a,b) and torch.equal(u,v)
        assert all(right[k]==val for k,val in left.items())
        trials.append(right)
    items = [summarize(trials[(t*15+e+j)%40],t,e)
             for j in range(3) for t in range(10) for e in range(15)]
    row = process(items)
    assert 0<row["position"]["dispersion"]<=row["shared"]["dispersion"]+1.e-7
    assert process(items[:150])["position"]["regret"]<1.e-7
    print("Tracing preserves allocations. Dispersion and pooled schedules checked on synthetic data.")


if __name__=="__main__":
    check()
