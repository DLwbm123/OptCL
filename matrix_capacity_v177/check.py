"""Synthetic stationarity, capacity spectrum and finite-depth direction tests."""
import json
from pathlib import Path
import torch
from direction import Polynomial,allocate,shrink,sq,tr,step


def verify():
    torch.set_num_threads(1)
    torch.manual_seed(75561)
    max_residual=0.
    capacity_gap=0.
    identity_error=0.
    cases=[]
    poly=Polynomial("cpu",torch.float32)
    for m in (4,10,27,64,128,256,512):
        n=m+24
        g=torch.randn(2,m,n,dtype=torch.float64)
        g[1,0]*=m**.5
        a=torch.randn(2,m,8,dtype=torch.float64)
        h=m*(a@tr(a))/sq(a)
        b,low,high=allocate(h,False,13)
        mismatch,_,_=allocate(h,True,13)
        assert low>0 and high<=2+1e-12
        assert (torch.linalg.eigvalsh(b)-torch.linalg.eigvalsh(mismatch)).abs().max()<1e-10
        v=g*(m/sq(g)).sqrt()
        z=b@v
        s=z@tr(z)
        vals,q=torch.linalg.eigh(s)
        y=-(q*shrink(vals)[:,None,:])@tr(q)@z
        x=b@y
        capacity=b@tr(b)-x@tr(x)
        eig=torch.linalg.eigvalsh(capacity)
        assert eig.min()>0
        capacity_gap=min(capacity_gap or float(eig.min()),float(eig.min()))
        kkt=v+torch.linalg.solve(capacity,x)
        max_residual=max(max_residual,float(kkt.abs().max()))
        radius=.0002*(m*n)**.5
        exact=x*(radius/sq(x).sqrt())
        out,_=step(g.float(),b.float(),poly,.0002)
        pre=(g*out).sum((-1,-2))
        assert pre.max()<0
        identity_error=max(identity_error,float((sq(out).sqrt()/radius-1).abs().max()))
        errors=(sq(out-exact).sqrt()/radius).flatten().tolist()
        cases.append(dict(m=m,random=errors[0],concentrated=errors[1]))
    zeros,_=step(torch.zeros(2,6,13),None,poly,.0002)
    assert not zeros.any() and max_residual<1e-9 and identity_error<1e-5
    return dict(kkt=max_residual,minimum_capacity=capacity_gap,length=identity_error,cases=cases)


if __name__=="__main__":
    print(json.dumps(verify(),indent=2))
