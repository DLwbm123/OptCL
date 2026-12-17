"""Isolate the final rounding operation with one fixed double-precision proposal."""
from pathlib import Path
import json
import torch
from trace_rule import Block,inner


def run():
    torch.set_num_threads(1)
    torch.manual_seed(10917)
    m,n,b=3,8,64
    start=(.1*torch.randn(b,m,n)).double()
    w=(start.float()+.02*torch.randn(b,m,n)).double()
    g=torch.randn_like(w)
    diag=w.new_full((b,n),1/n)
    v=torch.cat((diag,torch.zeros_like(diag)),-1)
    results=[]
    for i in range(7):
        lr=.1/2**i
        op=Block(start,"total",1,v)
        proposed,_=op.update(w,g,lr,.1,.0002)
        size=lr/.1*.0002*(m*n)**.5
        def parts(value):
            z=value-w
            first=2.*inner(op.residual(w),z)
            second=inner(op.apply(z),z)
            a=op.price.unsqueeze(-1)/size**2
            return [q.flatten() for q in (a*first,a*second,a*(first+second))]
        x,y,s=parts(proposed)
        t,u,r=parts(proposed.float().double())
        assert s.max()<1.000001
        j=int(r.argmax())
        results.append(dict(rate=lr,blocks=b,exact_peak=float(s.max()),round_peak=float(r.max()),
                            count_over_101=int((r>=1.01).sum()),worst_block=j,
                            formula_first=float(x[j]),formula_second=float(y[j]),
                            rounded_first=float(t[j]),rounded_second=float(u[j])))
    assert results[-1]["count_over_101"]>0
    Path("roundoff.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(results[0],results[-1])


if __name__=="__main__":
    run()
