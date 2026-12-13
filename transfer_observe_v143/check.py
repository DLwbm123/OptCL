"""Independent scalar quadrature and exact shared-gradient state restoration."""
from types import SimpleNamespace
import torch
from observer import gain,PathState,flat

torch.manual_seed(7)
for beta in (.9,.999):
    explicit=sum((j-1)/4*sum(beta**(s-j) for s in range(j,11)) for j in range(1,6))
    assert abs(explicit-gain(beta,5))<1.e-10
for text in (True,False):
    net=torch.nn.Linear(4,3,device="cuda")
    ps=list(net.parameters())
    t=SimpleNamespace(text=text,ps=ps,anchor=flat(ps),h=dict(lr=1.e-3),
                      task=SimpleNamespace(model=net,writable=ps))
    a=PathState(t)
    b=PathState(t)
    for j in range(1,21):
        if j==11:
            c=PathState(t,a,j-1)
        a.install(t)
        a.opt.zero_grad(set_to_none=True)
        net(torch.randn(8,4,device="cuda")).square().mean().backward()
        torch.nn.utils.clip_grad_norm_(ps,1.)
        a.opt.step()
        a.w=flat(ps)
        b.share(t)
        if j>=11:
            c.share(t)
        for alt in ([b] if j<11 else [b,c]):
            assert all(torch.equal(u,v) for u,v in zip(a.snapshot(t,j),alt.snapshot(t,j)))
print("quadrature and Adam/AdamW copies agree before and after reset")
