"""Independent algebraic checks for the old response and the finite matrix rotations."""
import math
import torch
from orbit import Orbit,common
from memory import Sketch,basis,Risk,pressure


def check(device="cpu"):
    torch.manual_seed(3919)
    def rnd(*shape):
        return torch.randn(*shape,device=device)
    shapes=[(5,7),(8,9,3,3),(31,16),(33,23),(8,1)]
    params=[rnd(*s) for s in shapes]
    drift=torch.cat([p.flatten() for p in params]).double()
    space=Orbit(params,drift,16)
    g=[torch.randn_like(drift) for _ in range(4)]
    a={str(i):space.pullback(h) for i,h in enumerate(g)}
    k,cert=common(a)
    assert 0.<cert["lower"] and cert["gap"]<2.e-5
    assert float(k.flatten(1).norm(dim=1).max())<=1.+1.e-9
    delta=1.e-5
    finite=(space.change(k,delta)[0]-space.change(k,-delta)[0])/(math.radians(delta)*math.sqrt(2.)*2)
    for i,h in enumerate(g):
        assert torch.allclose(finite@h,-(a[str(i)]*k).sum(),atol=1.e-6,rtol=1.e-6)
    err=0.
    for deg in [2.5,5.,10.]:
        d=space.change(k,deg)[0]
        for x,y in zip(space.d,d.split(space.lengths)):
            s=torch.linalg.svdvals(x)
            after=torch.linalg.svdvals(x+y.reshape_as(x))
            err=max(err,float((s-after).norm()/s.norm()))
    assert err<1.e-10
    for x in (a["0"]*0,-a["0"]):
        z,proof=common({"a":a["0"],"b":x})
        assert float(z.abs().max())<1.e-9 and proof["lower"]==0.
    c=4
    m=rnd(c,11)
    head=torch.nn.Linear(11,2*c).to(device)
    axes=basis(m,head.weight[:c].detach())
    sketch=Sketch(m,axes,[(rnd(c*2,p).half(),rnd(c*2,q).half(),rnd(c*2)*.01)
                          for p,q in space.shapes])
    x=drift.float().requires_grad_()
    u=sketch.action(x)
    v=rnd(*u.shape)
    actual=torch.autograd.grad((u*v).sum(),x)[0]
    torch.testing.assert_close(actual,sketch.adjoint(v),atol=2.e-6,rtol=2.e-5)
    old=torch.arange(c,device=device)
    risk=Risk(sketch,head,old,old+c,x.detach())
    calc,_=risk.gradient("pressure")
    cost=pressure(sketch.feature(sketch.action(x)),head.weight,head.bias,c)
    torch.testing.assert_close(torch.autograd.grad(cost,x)[0],calc,atol=2.e-6,rtol=2.e-5)
    return dict(max_svd_error=err,dual_gap=cert["gap"])


if __name__=="__main__":
    print(check("cuda" if torch.cuda.is_available() else "cpu"))
    if torch.cuda.is_available():
        import train
        cfg=train.source["read"]("lock.json")
        args=train.reference(cfg,1)
        assert args["settings"]==cfg["settings"] and sorted(sum(cfg["lanes"],[]))==list(range(1,37))
        print("ready")
