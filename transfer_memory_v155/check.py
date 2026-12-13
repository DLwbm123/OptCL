"""Small exhaustive bounds, signed rotations, tie semantics and a known rank-one state."""
import itertools
import numpy as np
import torch
from torch.nn import functional as F

from decision import PlaneCosts,select
from summary_state import Summary,negative_margin,lookup,new_losses,compare_boundary,rebuild


def check():
    rnd = np.random.default_rng(491)
    for k,n in itertools.product((3,4),range(3,7)):
        a = rnd.normal(size=(k,n,3))
        mask = rnd.uniform(size=(n,3))>.25
        mask[:,0],a[:,:,0] = True,0.
        mask[0,1],a[:,0,1] = True,1.
        ix,cert = select(a,mask)
        best = np.where(mask,a,-np.inf).max(2).sum(1)
        def val(i):
            return min(a[:,np.arange(n),list(i)].sum(1)/best)
        exact = max(val(p) for p in itertools.product(*(np.where(m)[0] for m in mask)))
        assert cert["lower"]-1.e-9 <= exact <= cert["upper"]+1.e-9
        assert abs(val(ix)-cert["lower"])<1.e-9
        a[0]=0.
        ix,cert=select(a,mask)
        assert cert["degenerate"] and not ix.any()

    torch.manual_seed(1701)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for width in (20,37):
        old,new = torch.randperm(width,device=dev)[:20].reshape(2,-1).sort().values
        y = new[torch.arange(160,device=dev)%10]
        z = torch.randint(-2,3,(len(y),width),device=dev).float()
        z[:20]=0.
        full,within,outside,_ = compare_boundary(z,y,old,new).T
        assert torch.equal(full,within&outside)
        inside,cross=new_losses(z,y,new)
        ce=F.cross_entropy(z,y,reduction="none")
        torch.testing.assert_close(F.softplus(negative_margin(z[:,new],lookup(y,new))),inside)
        assert (ce<=inside+cross+1.e-5).all()
        torch.testing.assert_close(torch.expm1(ce),torch.expm1(inside)+torch.expm1(cross),
                                   atol=1.e-4,rtol=1.e-5)
    rand=lambda *shape:torch.randn(*shape,device=dev)
    params = [rand(9,6),rand(4,3,2,2),rand(3,2)]
    drift = rand(sum(p.numel() for p in params))
    s=Summary(6)
    for j in range(3):
        gs=[torch.outer(rand(len(p)),rand(p.numel()//len(p))).view_as(p) for p in params]
        gs[2].zero_()
        s.record(rand(()),gs)
        for p,w in zip(gs,s.factors[-1]):
            torch.testing.assert_close(p,rebuild(w).view_as(p),atol=2.e-4,rtol=.0015)
    v,st,_,_=s.recover(params,0*drift,3)
    torch.testing.assert_close(v["static"],v["memory"])
    assert st["weight_move"]==0.
    v,st,prior,est=s.recover(params,drift,3)
    mat=torch.stack([torch.cat([rebuild(g).flatten() for g in row]) for row in s.factors])
    torch.testing.assert_close(est,prior+mat@drift,atol=1.e-4,rtol=1.e-4)
    torch.testing.assert_close(v["memory"].norm(),v["shuffled"].norm())
    for right in (False,True):
        signals={k:rand(len(drift)) for k in ("teacher","new","within","outside")}
        guard=rand(len(drift))
        axes=PlaneCosts(params,drift,signals,guard,right,10.)
        for j in (1,2):
            ix=np.where(axes.allowed[:,j],j,0)
            step=axes.axes.change(axes.chord(ix))
            assert guard.double()@step<=0
            torch.testing.assert_close((drift.double()+step).norm(),drift.double().norm())
            for name,g in signals.items():
                pred=axes.gains[name][np.arange(len(ix)),ix].sum()
                assert abs(float(g.double()@step)+pred)<1.e-9
    print("passed",dev,flush=True)


if __name__=="__main__":
    check()
