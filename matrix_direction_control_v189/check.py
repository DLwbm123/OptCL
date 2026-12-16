"""Check the substitute lengths and tangent signs on wide and tall matrices."""
import json
import torch
from control import length,linear,original,core
from geometry import Metric


def check():
    torch.manual_seed(189120)
    cases = []
    metric = Metric("cpu",torch.float32)
    for m,n in [(24,12),(16,16),(12,32)]:
        w0 = torch.randn(5,m,n)
        g = torch.randn_like(w0)
        w = w0-.04*g
        g[0].zero_()
        x = torch.randn(n,n)
        h = x@x.T
        h /= h.trace()
        b,_ = core.factor(h,1,.03)
        args = (g,w,w0,b[None],(h@b)[None],None,metric)
        d,_ = original(*args)
        z,t = length(*args)
        v,l = linear(*args)
        err = float((d.norm(dim=(1,2))-z.norm(dim=(1,2))).abs().max())
        assert err<1e-6 and t[:,2].amin()>-1.e-6 and l[:,2].amin()>-1.e-5
        assert all(not y[0].count_nonzero() and torch.all((y[1:]*g[1:]).sum((1,2))>0) for y in (d,z,v))
        cases.append(dict(m=m,n=n,error=err,active=float(t[:,0].mean()),
                          angular_difference=float((d-z).norm()),metric_difference=float((v-d).norm())))
    return cases


if __name__=="__main__":
    print(json.dumps(check(),indent=2))
