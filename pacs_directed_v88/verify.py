from pathlib import Path
import sys
import torch
import numpy as np
from scipy.optimize import minimize
root=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(root),str(root/"pacs_response_v50")]
from cone import correction,check
from pacs_realized_v83.realized import search

torch.manual_seed(813)
torch.set_num_threads(1)
error=0.
for k in (2,7,100):
    d=torch.randn(100,k,dtype=torch.double)
    y=torch.randint(k,(len(d),))
    p=d+correction(d,y)
    assert torch.allclose(p.amax(1),p.gather(1,y[:,None]).flatten(),atol=1.e-10)
    assert correction(p,y).norm()<1.e-10
    assert (p.mean(1)-d.mean(1)).norm()<1.e-10
    check(d,y)
    if k<=7:
        for s,b,truth in zip(d.numpy(),p.numpy(),y.numpy()):
            idx=np.arange(k)!=truth
            a=np.eye(k)[truth]-np.eye(k)[idx]
            v=minimize(lambda z: .5*np.sum((z-s)**2),s,jac=lambda z:z-s,method="SLSQP",
                       constraints={"type":"ineq","fun":lambda z:a@z,"jac":lambda z:a},
                       options={"ftol":1.e-12})
            assert v.success
            error=max(error,float(np.linalg.norm(v.x-b)))
    z=torch.zeros(2,k,dtype=torch.double)
    z[0,1]=1.
    z[1,1:]=1.
    bounds=correction(z,torch.zeros(2,dtype=torch.long)).square().sum(1)
    assert torch.allclose(bounds,torch.tensor([.5,1.-1./k],dtype=torch.double))
for c in (0.,.01,.4,1.):
    a,log=search(np.full(3,.5),lambda t,p:((1.-t)**2,c*t*t),(1.,0.),(0.,c),1.)
    assert log["loss"]<=min(c,log["base"])+1.e-10
print("200 independent quadratic checks, tight examples, endpoint safeguards",error)
assert error<1.e-7
