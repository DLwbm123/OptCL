"""Compare the guarded method with the original at identical FP32 states."""
import json
from pathlib import Path
import torch
from trial import Grouped
from guarded import Block,Original,filter_step


def check(mode):
    torch.manual_seed(10917)
    m,n,b=3,8,64
    start=.1*torch.randn(b,m,n)
    w=start+.02*torch.randn(b,m,n)
    g=torch.randn_like(w)
    diag=w.new_full((b,n),1/n)
    h=torch.zeros_like(diag)
    prior=torch.cat((diag,h),-1)
    a=Block(start,mode,1,prior)
    o=Original(start,mode,1,prior)
    rates=[.1/(2**k) for k in range(7)]
    for rate in rates:
        candidate,z=o.update(w,g,rate,.1,.0002)
        result,q=a.update(w,g,rate,.1,.0002)
        s=rate/.1*.0002*(m*n)**.5
        ratio=o.price.flatten()*z[:,-1]/s**2
        stop=ratio>1.
        assert torch.equal(candidate[~stop],result[~stop])
        assert torch.equal(result[stop],w[stop])
        assert torch.equal(q[:,-1][stop],torch.zeros_like(q[:,-1][stop]))
        assert a.safe<1.e-5
        assert torch.equal(a.current,o.current) and torch.equal(a.h,o.h)
    assert a.counts[0]==b*len(rates)
    assert (a.counts[1]>0)==(mode=="total")
    return dict(proposals=int(a.counts[0]),blocked=int(a.counts[1]),over_one_percent=int(a.counts[2]),
                raw_excess=float(a.actual),actual_excess=float(a.safe))


if __name__=="__main__":
    torch.set_num_threads(1)
    y=torch.tensor([1.,1.00001,.99999])
    a=torch.zeros(3,1,1)
    assert filter_step(a,a+1.,y).flatten().tolist()==[1.,0.,1.]
    out={k:check(k) for k in ("total","line")}
    Path("checks.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(out)
