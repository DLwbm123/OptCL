"""Check the paired allocation with explicit augmented least squares."""
from types import SimpleNamespace
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from response_optimizer.step import factor,contrast
from response_optimizer.orbit import solve,average


def run():
    torch.set_num_threads(1)
    torch.manual_seed(101)
    differences = []
    for i in range(30):
        x = torch.randn(40,8,dtype=torch.double)
        z = torch.randn(3,40,8,dtype=torch.double)
        w = torch.randn(30,8,dtype=x.dtype)
        if i%3==1:
            z[:,20:] = z[:,:20]
        if i%3==2:
            z[:,20:] = -z[:,:20]
        _,d,scale,g = factor(x)
        ctl = SimpleNamespace(x=x,design=d,factor=torch.linalg.cholesky(g),n=15)
        a,log = solve(z,w,ctl)
        h = torch.cat([x,torch.ones(len(x),1)],dim=1)
        augmented = torch.cat([h,torch.eye(9,dtype=x.dtype)[:-1]*scale.sqrt()])
        proj = augmented@torch.linalg.pinv(augmented)
        old = contrast((z@w[:-10].T).reshape(3,len(x),-1,10))
        cur = contrast(z@w[-10:].T)
        target = average(cur.sum(0))
        def loss(v):
            t = torch.as_tensor(v)
            shared = torch.einsum("i,ijk->jk",t,cur)
            historic = torch.einsum("i,ijkl->jkl",t,old)
            dest = torch.cat([target-shared,torch.zeros(8,10)])
            y = torch.cat([shared,torch.zeros(8,10)])
            return float((dest-proj@dest).square().sum()+(proj@y).square().sum()+historic.square().sum()/2)
        ref = minimize(lambda v:loss(v)/10000.,np.full(3,.15),bounds=[(0,1)]*3,
                       method="SLSQP",options=dict(ftol=1.e-14,maxiter=250))
        assert ref.success and abs(loss(a)-log["loss"])<1.e-8
        differences.append(abs(loss(a)-10000.*ref.fun))
        assert 0.<=log["exposure"]<=1.
        if i%3==2:
            assert np.max(np.abs(a))<1.e-8 and abs(log["exposure"])<1.e-8
    print("Worst objective difference",max(differences))
    assert max(differences)<1.e-6


if __name__=="__main__":
    run()
