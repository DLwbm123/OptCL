"""Verify every oracle bound against discrete enumeration and test active-margin derivatives."""
import itertools
import numpy as np
import torch
from hinge import solve,value,optimize,winners
from summary_state import compare_boundary


def check():
    rng=np.random.default_rng(7645)
    cases=0
    for n,k in itertools.product(range(2,7),range(3,6)):
        for _ in range(3):
            g=rng.normal(size=(k,n,3))
            g[:,:,0]=0.
            allow=rng.random((n,3))<.8
            allow[:,0]=True
            start=optimize(g[0],g[1],allow)[0]["maximin"]
            x,b=solve(g,allow,start,rounds=18)
            capacity=np.where(allow,g,-np.inf).max(2).sum(1)
            if min(capacity)==0:
                assert not x.any() and b["degenerate"]
                continue
            unit=g/capacity[:,None,None]
            def utility(ix):
                return value(unit[:,np.arange(n),list(ix)].sum(1))
            best=max(utility(t) for t in itertools.product(*(np.where(m)[0] for m in allow)))
            assert abs(utility(x)-b["lower"])<1e-8
            assert b["lower"]>=max(utility(start),0.)-1e-8
            assert b["lower"]<=best+1e-8 and b["upper"]>=best-1e-8
            cases+=1
    dev="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(471)
    for d in (12,29):
        old,new=torch.randperm(d,device=dev)[:12].reshape(2,6).sort().values
        y=new[torch.arange(72,device=dev)%6]
        z=torch.randint(-2,3,(len(y),d),device=dev).float()
        z[:12].zero_()
        z.requires_grad_(True)
        truth=compare_boundary(z.detach(),y,old,new)
        for j,(loss,mask) in enumerate(winners(z,y,new)):
            assert torch.equal(mask,truth[:,j+1])
            grad=torch.autograd.grad(loss.sum(),z,retain_graph=j==0)[0]
            assert not grad[~mask].any()
            assert (grad[mask,y[mask]]<0.).all()
            torch.testing.assert_close(grad.sum(1),torch.zeros_like(loss))
            assert (grad.count_nonzero(1)==2*mask.long()).all()
    print("passed",dev,cases,"instances with positive capacity",flush=True)


if __name__=="__main__":
    check()
