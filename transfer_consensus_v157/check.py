"""Verify paired calibration, the debiasing identity, a normalized solver and old state."""
import itertools
import numpy as np
import torch
from calibrate import halves,penalties,peak,total,solve,value,optimize,winners
from hinge import solve as original
from summary_state import Summary,compare_boundary
from retained import recover


def check():
    dev="cuda" if torch.cuda.is_available() else "cpu"
    rng=np.random.default_rng(51498)
    torch.manual_seed(401)
    for ids,c in [(torch.arange(150,device=dev),10),(np.arange(120),15)]:
        for fold in halves(ids,c):
            counts=np.bincount(np.asarray(fold.tolist())%c)
            assert counts.min()==len(fold)//c and counts.max()-counts.min()<=1
    checks=0
    for n in range(2,7):
        for _ in range(6):
            arr=rng.normal(size=(9,n,3))
            arr[:,:,0]=0.
            arr[:,0,1]=1.
            allow=rng.random(size=(n,3))>.2
            allow[:,0]=allow[0,1]=True
            a=optimize(arr[0],arr[1],allow)[0]["maximin"]
            b=optimize(arr[2],arr[3],allow)[0]["maximin"]
            base=optimize(arr[4],arr[5],allow)[0]["maximin"]
            g,h=arr[-2:]
            step=rng.uniform(.01,1.,size=n)
            blocks=[1,n-1]
            p,debt,stats=penalties(g,h,a,b,step,blocks,133)
            _,swapped,other=penalties(h,g,b,a,step,blocks,133)
            assert np.allclose(swapped["consensus"],debt["consensus"])
            assert 0<=stats["gamma"]<=1+1.e-8
            target=min((total(p,a)+total(p,b))/2,(total(g,b)+total(h,a))/2)
            assert abs(stats["calibrated_pilots"]-target)<1.e-9
            _,same,meta=penalties(g,g,a,b,step,blocks,133)
            assert not same["consensus"].any() and not meta["gamma"]
            signals=np.stack([arr[4],arr[5],arr[6],arr[3],p])
            norm=np.array([peak(s,allow) for s in signals])[:,None,None]
            for k in ("pool","consensus","length","permuted","worst"):
                x=signals.copy()
                x[-1]-=debt[k]
                unit=x/norm
                ix,cert=solve(unit,allow,base,rounds=12)
                def obj(combo):
                    return value(unit[:,np.arange(n),list(combo)].sum(1))
                best=max(obj(z) for z in itertools.product(*(np.where(m)[0] for m in allow)))
                assert cert["lower"]-1.e-9<=best<=cert["upper"]+1.e-9
                assert abs(obj(ix)-cert["lower"])<1.e-9
                if k=="pool":
                    ref,info=original(x,allow,base,rounds=12)
                    assert (ix==ref).all() and abs(info["lower"]-cert["lower"])<1.e-8
                checks+=1
    # Check the exact retained-state routine without loading training resources.
    params=[torch.zeros((5,9),device=dev),torch.zeros((4,3,2,2),device=dev)]
    s=Summary(6)
    for _ in range(4):
        s.record(torch.randn((),device=dev),[torch.randn_like(p) for p in params])
    d=torch.randn(sum(p.numel() for p in params),device=dev)
    v,stats,_,_=s.recover(params,d,427)
    s.full_static=None
    r,meta=recover(s,params,d)
    torch.testing.assert_close(r,v["memory"])
    assert meta["bytes"]==stats["bytes"]
    y=torch.arange(6,12,device=dev).repeat(8)
    z=torch.randint(-2,3,(len(y),29),device=dev).float()
    z[:10].zero_()
    old,new=torch.arange(12,device=dev).reshape(2,-1)
    won=compare_boundary(z,y,old,new)[:,2]
    updated=z+torch.randn_like(z)*2
    def loss(z):
        other=z.index_fill(1,new,-torch.inf).max(1).values
        return torch.nn.functional.softplus(other-z.gather(1,y[:,None]).flatten())
    torch.testing.assert_close(winners(z,y,new)[1][0],loss(z)*won)
    assert (won!=winners(updated,y,new)[1][1]).any()
    assert not torch.equal(loss(updated)*won,winners(updated,y,new)[1][0])
    print("passed",dev,checks,"enumerations",flush=True)


if __name__=="__main__":
    check()
