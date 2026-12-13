"""Impulse response from one decision on a shared, already rotated history."""
import sys
from pathlib import Path
import torch

root=Path.cwd().parent
sys.path[:0]=[str(root/"transfer_feedback_v142"),str(root/"transfer_transport_v144")]
from feedback import Task,Copy,state,flat,v141,now
from transport import Controller,response


def measure(x,z):
    # Error denominator is the planned effect, even when the actual effect is tiny.
    assert x.shape==z.shape
    u=x.double()
    v=z.double()
    n=v.norm()
    l=u.norm()
    diff=(u-v).norm()
    dot=u@v
    assert torch.isfinite(diff) and n>0 and l>0
    return dict(actual=float(l),target=float(n),length=float(l/n),cosine=float(dot/(l*n)),
                projection=float(dot/n.square()),error=float(diff/n),actual_error=float(diff/l))


def intervention(t,k):
    t.start()
    ctrl=Controller(t.matrices,t.opt,"joint",t.cfg["angle"],k)
    group=t.opt.param_groups[0]
    b1,b2=group["betas"]
    for j,(x,y) in t.batches():
        before=flat(t.matrices)
        ctrl.begin(j)
        if j==t.cut:
            passive0=-b1*flat(ctrl.slots("exp_avg"))*response(
                b2*flat(ctrl.slots("exp_avg_sq")),group,j,0)[0]
        t.advance(j,x,y)
        if j==t.cut:
            none=state(t.ps,t.opt,j)
            raw=flat(t.matrices)
            grad=flat([p.grad for p in t.matrices])
            m=flat(ctrl.slots("exp_avg"))
            v=flat(ctrl.slots("exp_avg_sq"))
            s=response(v,group,j,0)[0]
            h=before-ctrl.anchor+passive0
            d0,_,_=ctrl.geom.change(-s*m-passive0,grad,h,j%2==0)
            now_change=(raw+d0)-raw
            assert (grad*now_change).sum(dtype=torch.float64)<=0 and (h*d0).sum(dtype=torch.float64)<=0
        ctrl.apply(before,None,j)
        if j==t.cut:
            break
    joint=state(t.ps,t.opt,j)
    assert torch.equal(joint[2],none[2])
    d=joint[0].double()-none[0]
    e=joint[1].double()-none[1]
    assert d.norm()>0 and e.norm()>0 and d[~t.mask].norm()==0 and e[~t.mask].norm()==0
    assert torch.equal(d[t.mask],flat(t.matrices).double()-raw)
    s,a=response(none[2].double(),group,j,k)
    z=d-(a-s)*e
    lump=(none[0].double()+z).to(none[0].dtype)
    sources={"none":none,"write":(joint[0],*none[1:]),"joint":joint,"lump":(lump,*none[1:])}
    return sources,d,e,z,ctrl.finish(),measure(d[t.mask],now_change)


def zero_pair(t,src,k):
    a,b=[Copy(t.ps,t.opt,src[key],t.cut) for key in ("none","joint")]
    for c in (a,b):
        for p in c.params:
            p.grad=torch.zeros_like(p)
        for _ in range(k):
            c.opt.step()
    return b.vector().double()-a.vector()


def precision(t,src,k,z):
    mode=torch.get_float32_matmul_precision()
    cudnn=torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32=False
        assert not torch.backends.cuda.matmul.allow_tf32
        if t.text:
            t.model.float()
            assert all(p.dtype==torch.float32 for p in t.model.parameters())
            assert list(map(id,t.ps))==[id(p) for p in t.model.parameters() if p.requires_grad]
        else:
            t.predict=lambda x,y:(t.model(x.float()),y)
        w=[]
        for key in ("none","joint"):
            t.start(src[key])
            for j,(x,y) in t.batches():
                if j>t.cut:
                    t.advance(j,x,y)
                if j==t.cut+k:
                    break
            w.append(flat(t.ps))
        return measure(w[1].double()-w[0],z)
    finally:
        torch.set_float32_matmul_precision(mode)
        torch.backends.cudnn.allow_tf32=cudnn


def run(i,cfg):
    torch.cuda.reset_peak_memory_stats()
    started=now()
    t=Task(i,cfg)
    print("ready",i,flush=True)
    k=cfg["horizon"]
    src,d,e,z,stats,timing=intervention(t,k)
    control={"zero":measure(zero_pair(t,src,k),z)}
    assert torch.equal(src["joint"][0],src["write"][0])
    assert torch.equal(src["write"][1],src["none"][1])
    base={}
    weight={}
    readings=[]
    scores={}
    for index,key in enumerate(cfg["arms"],1):
        t.start(src[key])
        if key=="none":
            shared=Copy(t.ps,t.opt,src["joint"],t.cut)
            same=d.clone()
            group=t.opt.param_groups[0]
            b1=group["betas"][0]
        def record(h):
            current=flat(t.ps)
            if key=="none":
                base[h]=current
                return
            if key=="write":
                weight[h]=current
            y=current.double()-base[h]
            readings.append(dict(arm=key,lag=h,**measure(y,z)))
            if key=="joint" and h>0:
                readings.append(dict(arm="moment",lag=h,**measure(current.double()-weight[h],z-d)))
            if key=="joint" and h==k:
                control["live_vs_shared"]=measure(y,same)
        record(0)
        for j,(x,y) in t.batches():
            h=j-t.cut
            if h<=0:
                continue
            t.advance(j,x,y)
            if key=="none" and h<=k:
                shared.step(t.ps)
                v=flat([t.opt.state[p]["exp_avg_sq"] for p in t.ps])
                s=response(v.double(),group,j,0)[0]
                same.addcmul_(s,e,value=-(b1**h))
                if h==k:
                    matched=shared.vector().double()-flat(t.ps)
                    control.update(shared=measure(same,z),copy=measure(matched,same))
                    del shared
            if h in t.lags:
                record(h)
        assert j==t.steps
        scores[key]=t.evaluate()
        print("stage",i,index,round(now()-started,1),flush=True)
    del base,weight
    control["fp32"]=precision(t,src,k,z)
    return dict(i=i,kind=t.kind,order=t.order,seed=t.seed,split="development",cut=t.cut,
                steps=t.steps,stats=stats,action=timing,control=control,history=readings,
                scores=scores,seconds=now()-started,peak_mib=torch.cuda.max_memory_allocated()/2**20)
