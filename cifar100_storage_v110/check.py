"""CPU checks of the two neighbours and selection objective, using synthetic numbers only."""
from pathlib import Path
import sys
from itertools import combinations
import math
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from response_optimizer.undo import (encode,restore,same,blocks,pack,unpack,adjacent,rewind,squared,plane)


def identities():
    # Every word pattern is tested both with positive and negative sign, including signed zeros.
    codes=torch.arange(65536).bitwise_left_shift(16).int().view(torch.float32)
    x=codes.view(-1,256)
    x=torch.where(torch.isfinite(x),x,0.)
    values=torch.arange(256,dtype=torch.uint8).view(8,32)
    assert torch.equal(pack(unpack(values)),values)
    for s in [0.,1.e-44,1.e-25,.0003,1.,1.e15,3.e38]:
        t=torch.full_like(x[:,:1],s)
        a,b,p,q=adjacent(x,t)
        fwd=torch.where(p,a,x)
        back=torch.where(q,b,x)
        assert same(rewind(fwd,t,pack(~p)),x).all()
        assert same(rewind(back,t,pack(q)),x).all()
    print("neighbour checks",x.numel()*7*2)


def cases():
    torch.manual_seed(356572)
    torch.set_num_threads(1)
    wrong=0
    for n in (1,19,255,256,263,1024,1025,2048,2176,65536,11176512):
        x=torch.randn(n)*.01
        x[0]=-0.
        z=x+torch.randn_like(x)*.0003
        for mode in ("selected","single","uniform"):
            live,code,log=encode(x,z,mode)
            assert same(restore(live,code),x).all()
            expected=log["one"]-(log["best_gain"] if mode=="selected" else
                                 log["uniform_gain"] if mode=="uniform" else 0.)
            assert math.isclose(log["distortion"],expected,rel_tol=1e-9,abs_tol=1e-15)
            assert log["distortion"]<=log["one"]<=log["energy"]
            assert log["best_gain"]>=log["uniform_gain"]-1.e-14
            if mode=="selected":
                wrong+=log["naive_wrong"]
                if n==11176512:
                    print("test backbone total plus new rows",log["bytes"]+4*5130)
        if n in (2048,2176):
            a,b=blocks(x),blocks(z)
            previous=squared(a,b)
            first,_,_,e1=plane(a,b,previous,n%256)
            _,_,_,e2=plane(first,b,e1,n%256)
            brute=max(sum(float(e1[j]-e2[j]) for j in subset)
                      for subset in combinations(range(len(e1)),len(e1)//4))
            assert math.isclose(brute,log["best_gain"],abs_tol=1e-14)
    assert wrong>0
    z=torch.zeros(786)
    z[0]=-0.
    assert same(restore(*encode(z,z)[:2]),z).all()
    print("33 records and 2 exhaustive allocations",int(wrong),"naive inverse differences")


if __name__=="__main__":
    identities()
    cases()
