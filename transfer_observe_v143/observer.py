"""Estimate an unobserved reference with occasional present-task gradient probes."""
from pathlib import Path
import json
import sys
import runpy
import torch

root=Path.cwd().parent
src=root/"transfer_state_v141"
sys.path.insert(0,str(src))
v141=runpy.run_path(str(src/"train.py"))
Task=v141["Task"]
from state import state,restore,flat,write,gram,features
from engine import now

coef=json.loads((root/"transfer_feedback_v142/coefficients.json").read_text())["DMV"]
assert coef[1]==0


class PathState:
    """Own optimizer state and a flat trainable-weight vector. Share one model."""
    def __init__(self,t,source=None,step=0):
        self.calls=0
        self.probes=0
        self.opt=v141["shared"]["start"](t.task,t.text,t.h)
        if source is None or step==0:
            self.w=t.anchor
        else:
            source.install(t)
            s=state(t.ps,source.opt,step)
            restore(t.ps,self.opt,s,step)
            self.w=source.w

    def install(self,t):
        write(t.ps,self.w)
        t.opt=self.opt

    def advance(self,t,j,x,y,turn=False):
        self.install(t)
        raw=t.advance(j,x,y,turn=turn,split=turn)
        self.w=flat(t.ps)
        self.calls+=1
        self.probes+=1
        return self.w.double()-raw if turn else None

    def share(self,t):
        # Called directly after the observed step, while .grad holds its clipped gradient.
        self.install(t)
        assert all(p.grad is not None for p in t.ps)
        self.opt.step()
        self.w=flat(t.ps)
        self.calls+=1

    def snapshot(self,t,j):
        self.install(t)
        return state(t.ps,self.opt,j)


def gain(beta,k):
    # Last-step secant to integrated response, under a ramp followed by zero innovations.
    z=total=0.
    for j in range(2*k):
        z=beta*z+(j/(k-1) if j<k else 0.)
        total+=z
    return total


def predict(s1,s0,probe,c,group,j,k,local):
    x,_=features(probe,s1,c,j,group)
    true,_=features(s0,s1,c,j,group)
    def score(f):
        return coef[0]*f[0]+coef[2]*f[2]+coef[3]*f[3]
    out=[c.clone(),x[0],score(x),true[0],score(true)]
    if local:
        b1,b2=group["betas"]
        out.append(c+gain(b1,k)*x[2]+gain(b2,k)*x[3])
    return out


def run(i,cfg):
    start=now()
    torch.cuda.reset_peak_memory_stats()
    t=Task(i,cfg)
    k=cfg["window"]
    t.start()
    assert k==cfg["probe_stride"]==5 and not any(
        isinstance(m,torch.nn.Dropout) and m.training and m.p>0 for m in t.model.modules())
    live,base,sparse=[PathState(t) for _ in range(3)]
    total=torch.zeros_like(t.anchor,dtype=torch.float64)
    blocks=t.steps//(2*k)
    samples=[]
    print("ready",i,flush=True)
    for j,(x,y) in t.batches():
        phase=(j-1)%(2*k)+1
        complete=j<=blocks*2*k
        active=complete and phase<=k
        probe=j%k==0
        if complete and phase==1:
            local=PathState(t,live,j-1)
            partial=PathState(t,live,j-1)
            sub=torch.zeros_like(total)
        base.advance(t,j,x,y)
        if complete:
            local.advance(t,j,x,y)
        if probe and complete:
            sparse.advance(t,j,x,y)
            if active:
                partial.advance(t,j,x,y)
        inc=live.advance(t,j,x,y,turn=active)
        if active:
            total.add_(inc)
            sub.add_(inc)
        if not probe and complete:
            sparse.share(t)
            if active:
                partial.share(t)
        if complete and phase==k:
            main=live.snapshot(t,j)
            group=live.opt.param_groups[0]
            a=predict(main,base.snapshot(t,j),sparse.snapshot(t,j),total,group,j,k,False)
            b=predict(main,local.snapshot(t,j),partial.snapshot(t,j),sub,group,j,k,True)
            assert partial.calls==k and partial.probes==1
            if j==k:
                assert all(torch.equal(u,v) for u,v in zip(a,b))
            del main,partial
        if complete and phase==2*k:
            if j==2*k:
                assert torch.equal(base.w,local.w)
            assert local.calls==2*k and sparse.calls==j and sparse.probes==j//k
            samples.append(dict(step=j,global_gram=gram(a+[live.w.double()-base.w]),
                                local_gram=gram(b+[live.w.double()-local.w])))
            del a,b,local
            if len(samples) in (1,blocks//2,blocks):
                print("stage",i,len(samples),round(now()-start,2),flush=True)
    assert j==t.steps==live.calls==base.calls and len(samples)==blocks
    stats=t.engine.finish()
    assert stats["steps"]==blocks*k
    scores={}
    for key,s in [("base",base),("live",live)]:
        s.install(t)
        scores[key]=t.evaluate()
    return dict(i=i,kind=t.kind,order=t.order,seed=t.seed,split="development",
                initial=t.initial,steps=j,rotations=stats,blocks=samples,scores=scores,
                probes=sparse.probes,n_params=t.anchor.numel(),seconds=now()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
