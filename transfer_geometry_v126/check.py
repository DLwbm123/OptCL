"""Compare to explicit Jacobians, then run a small optimizer with two factors."""
import torch
from torch import nn
from run import Diagnostic, Controller
from components import Component,measure
from response_control.step_budget import Product


def low_dimension():
    err=0.
    for i in range(120):
        r=1+i%3
        n=6+i%6
        m=4+i%5
        k=r+(i//2)%(n-r+1)
        a,b=[torch.randn(*s,dtype=torch.float64) for s in ((r,n),(m,r))]
        u=torch.linalg.qr(torch.randn(n,k,dtype=torch.float64)).Q
        layer=Product(a,b,u)
        t=Component(layer,"outer")
        h=Component(layer,"inner")
        eye=torch.eye(r*(n+m),dtype=torch.float64)
        dx,dy=layer.unpack(eye)
        jac=((b@dx+dy@a)@u).flatten(1).T
        exact=torch.linalg.pinv(jac)@jac
        sub=t(eye)
        residual=h(eye)
        assert int(torch.linalg.matrix_rank(sub,atol=1.e-8))==t.dimensions[0]
        assert int(torch.linalg.matrix_rank(residual,atol=1.e-8))==t.dimensions[1]
        assert int(torch.linalg.matrix_rank(jac,atol=1.e-8))==sum(t.dimensions)
        for gap in (sub+residual-exact,sub@residual,sub@sub-sub,residual@residual-residual,
                    sub.T-sub,residual.T-residual):
            err=max(err,float(gap.abs().max()))
    print("explicit matrices, 120 cases",err)
    assert err<1.e-7


def small(rule):
    torch.manual_seed(2316)
    layers=[nn.Module() for _ in range(2)]
    for i,l in enumerate(layers):
        l.a=nn.Parameter(torch.randn(3,11))
        l.b=nn.Parameter(torch.randn(9+i,3))
    opt=torch.optim.AdamW([p for l in layers for p in l.parameters()],lr=.0002,weight_decay=0.)
    ctrl=Diagnostic(layers,rule) if rule!="original" else Controller(layers,"joint")
    ctrl.tasks=1
    ctrl.history=[torch.linalg.qr(torch.randn(11,5)).Q for l in layers]
    ctrl.start(opt,4)
    for i in range(12):
        for l in layers:
            for p in (l.a,l.b):
                p.grad=torch.randn_like(p)
        opt.step()
    checks=ctrl.checks
    assert len(checks)==3
    assert max(v["gain_error"] for v in checks)<.005
    if rule!="original":
        for v in checks:
            assert v["dim_T"]==39 and v["dim_R"]==30
            assert max(v["composition"],v["pieces"])<1.e-5
    ctrl.finish(None,0,0,None,0,save=False)
    return torch.cat([p.flatten() for l in layers for p in l.parameters()]),checks


if __name__=="__main__":
    torch.manual_seed(668)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    low_dimension()
    x,g=small("original")
    y,h=small("joint")
    assert torch.equal(x,y)
    assert all(all(v==b[k] for k,v in a.items()) for a,b in zip(g,h))
    for name in ("outer","inner","sham"):
        small(name)
    print("five runs, 60 steps, same joint trajectory")
