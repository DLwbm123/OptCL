"""Check response against real zero-gradient rollouts, not another formula."""
import copy
import torch
from transport import Controller,History,flat,response

torch.set_num_threads(1)
torch.manual_seed(283)
device="cuda" if torch.cuda.is_available() else "cpu"


def coast(opt,n):
    tmp=copy.deepcopy(opt)
    params=tmp.param_groups[0]["params"]
    for _ in range(n):
        for p in params:
            p.grad=torch.zeros_like(p)
        tmp.step()
    return flat(params)


def compare(factory,arm,angle):
    shapes=[(7,5),(7,5),(3,4,3,3),(1,7),(5,1)]
    ps=[torch.nn.Parameter(torch.randn(*s,device=device,dtype=torch.float64)) for s in shapes]
    opt=factory(ps,lr=.002,weight_decay=0.,betas=(.89,.995),eps=5.e-7)
    origin=flat(ps)
    hist=History(origin,.89) if arm!="write" else None
    ctrl=Controller(ps,opt,arm,angle,5,hist)
    shared=copy.deepcopy(opt)
    total=0.
    for j in range(1,17):
        old=flat(ps)
        for p in ps:
            p.grad=torch.randn_like(p)
            p.grad.flatten()[::3]*=1.e-9
        release0=coast(opt,1+ctrl.h)
        ctrl.begin(j)
        assert torch.allclose(old+ctrl.passive,release0,rtol=0,atol=1e-13)
        opt.step()
        for p,q in zip(ps,shared.param_groups[0]["params"]):
            q.grad=p.grad.clone()
        shared.step()
        before=flat(ps)
        m=flat(ctrl.slots("exp_avg"))
        v=flat(ctrl.slots("exp_avg_sq"))
        s,a=response(v,opt.param_groups[0],j,ctrl.h)
        predicted=old-a*m
        assert torch.allclose(predicted,coast(opt,ctrl.h),rtol=0,atol=1e-13)
        proxy=[torch.randn_like(p) for p in ps] if arm=="teacher" else None
        ctrl.apply(old,proxy,j)
        actual=coast(opt,ctrl.h)
        delta=flat(ps)-before
        total+=float(delta.norm())
        assert torch.equal(v,flat(ctrl.slots("exp_avg_sq")))
        assert float(flat([p.grad for p in ps])@delta)<=1.e-14
        if angle==0:
            assert torch.equal(flat(ps),before) and torch.equal(m,flat(ctrl.slots("exp_avg")))
        if arm=="write":
            assert torch.equal(m,flat(ctrl.slots("exp_avg")))
            assert torch.allclose(actual,predicted+delta,rtol=0,atol=1e-13)
            continue
        assert torch.allclose(hist.position,flat(shared.param_groups[0]["params"]),rtol=0,atol=1.e-13)
        assert hist.observe(flat(ps),origin,j)["rounding"]<1.e-12
        assert torch.allclose(actual-predicted,delta*a/s,rtol=0,atol=2e-13)
        if arm!="teacher":
            assert (actual-ctrl.anchor).norm()<=(predicted-ctrl.anchor).norm()+1e-12
        for u,w,shape in zip((predicted-release0).split(ctrl.geom.sizes),
                            (actual-release0).split(ctrl.geom.sizes),ctrl.geom.shapes):
            sv=lambda z:torch.linalg.svdvals(z.view(shape).cpu())
            assert torch.allclose(sv(u),sv(w),rtol=0,atol=1e-12)
    assert (total>0)==(angle>0)
    assert ctrl.finish()["worst"]<=0


for factory in (torch.optim.Adam,torch.optim.AdamW):
    for arm in ("joint","write","now","teacher"):
        compare(factory,arm,10)
    compare(factory,"joint",0)
print("Adam and AdamW zero-gradient trajectories, singular values, guard and identity agree on",device)
