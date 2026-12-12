from pathlib import Path
import sys
import numpy as np
from scipy.optimize import lsq_linear
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from coupled import Coupled,penalty
from response_optimizer.step import contrast


def solve():
    torch.manual_seed(129)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.double)
    matrix = lambda n:torch.cat([torch.randn(n,8),torch.ones(n,1)],1)
    xs = matrix(45)
    x = xs+matrix(45)*.15
    x[:,-1] = 1
    old = matrix(45)
    f = old.T@old/len(old)
    w = contrast(torch.randn(9,4))
    d = contrast(torch.randn(3,45,4))
    target = d.mean(0)+contrast(torch.randn(45,4))
    for rule in ("joint","local","separate"):
        op = Coupled(rule)
        op.prepare(xs,w)
        op.prepare(x,w+.1*contrast(w))
        a,log = op(d,target,x,None,f)

        def explicit(p):
            delta = torch.as_tensor(p[:3])
            b = torch.as_tensor(p[3:]).reshape(9,4)
            movement = torch.einsum("i,ijk->jk",delta,d)
            head = old@op.map@b
            body = old@(op.inherited+op.fit(movement))
            pieces = [target-movement-x@b,penalty(x).sqrt()*b[:-1]]
            pieces += [head,body] if rule=="separate" else [head+body]
            return torch.cat([r.flatten() for r in pieces]).numpy()
        n = 3+w.numel()
        rhs = explicit(np.zeros(n))
        design = np.stack([rhs-explicit(v) for v in np.eye(n)],1)
        lo = np.r_[np.zeros(3),np.full(n-3,-np.inf)]
        hi = np.r_[np.ones(3),np.full(n-3,np.inf)]
        sol = lsq_linear(design,rhs,bounds=(lo,hi),tol=1.e-12)
        direct = np.square(explicit(sol.x)).sum()
        assert np.isfinite(sol.x).all() and abs(2*sol.cost-direct)<1.e-8
        assert sol.success and abs(log["loss"]-2*sol.cost)<1.e-7
        np.testing.assert_allclose(a,sol.x[:3],atol=1.e-8)
        pred = op.amend(x,target,f,log)
        ref = np.linalg.lstsq(design[:,3:],rhs,rcond=None)[0]
        np.testing.assert_allclose(pred.flatten(),ref,atol=1.e-8)
        print(rule,"objective error",abs(log["loss"]-2*sol.cost),"writeback max",np.max(abs(pred.numpy().flatten()-ref)))


if __name__=="__main__":
    solve()
