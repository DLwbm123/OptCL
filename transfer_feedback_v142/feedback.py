"""Matched-gradient Adam paths used only to measure direct carry and feedback."""
from pathlib import Path
import sys
import runpy
import torch
src=Path.cwd().parent/"transfer_state_v141"
sys.path.insert(0,str(src))
v141=runpy.run_path(str(src/"train.py"))
Task=v141["Task"]
from state import state,restore,write,flat,gram,features,mix
from replay import now
from turn import Proposal


class Copy:
    def __init__(self,params,source,origin,step):
        self.params=[torch.empty_like(p) for p in params]
        group=source.param_groups[0]
        assert len(source.param_groups)==1 and group["weight_decay"]==0.
        self.opt=type(source)(self.params,lr=group["lr"],weight_decay=0.,
                              betas=group["betas"],eps=group["eps"])
        restore(self.params,self.opt,origin,step)

    def step(self,params):
        for q,p in zip(self.params,params):
            q.grad=p.grad.detach()
        self.opt.step()
        for q in self.params:
            q.grad=None

    def vector(self):
        return flat(self.params)


def prefix(t,mode):
    t.start()
    if mode=="random":
        t.engine=Proposal(t.matrices,t.cfg["angle"],"random",t.seed)
    enabled=mode!="base"
    sums=[torch.zeros_like(t.anchor,dtype=torch.float64),torch.zeros((),device="cuda",dtype=torch.float64)]
    for j,(x,y) in t.batches():
        t.advance(j,x,y,turn=enabled,ledger=sums if enabled else None)
        if j==t.cut:
            break
    snapshot=state(t.ps,t.opt,t.cut)
    diag=t.engine.finish() if enabled else {}
    diag.update(correction=float(sums[0].norm()),energy=float(sums[1]))
    return snapshot,sums[0],diag


def snapshot_eval(t,v):
    # Does not touch the optimizer states or the training input stream.
    write(t.ps,v)
    return t.evaluate()


def direct(t,cs,ref,actual,lag,initial):
    zero=cs["00"].vector().double()
    m,v,mv=[cs[tag].vector().double() for tag in ("10","01","11")]
    d0=zero-ref.double()
    first=.5*((m-zero)+(mv-v))
    second=.5*((v-zero)+(mv-m))
    feedback=actual.double()-mv
    target=actual.double()-ref.double()
    error=float((d0+first+second+feedback-target).norm()/target.norm())
    assert error<1.e-9
    return dict(lag=lag,gram=gram([d0,first,second,feedback,target]),closure=error,
                initial_rounding=float((d0-initial).norm()/initial.norm()))


def ordinary(t,src,base,cut_base):
    t.start(src)
    for j,(x,y) in t.batches():
        if j>t.cut:
            t.advance(j,x,y)
    val=flat(t.ps)
    return dict(scores=t.evaluate(),start=float((src[0].double()-cut_base).norm()),
                end=float((val.double()-base).norm()))


def run(i,cfg):
    torch.cuda.reset_peak_memory_stats()
    t0=now()
    t=Task(i,cfg)
    print("ready",i,flush=True)
    ref=prefix(t,"base")[0]
    hist,correction,stats=prefix(t,"step")
    initial=hist[0].double()-ref[0]
    t.start(ref)
    opt0=t.opt
    t.start(hist)
    opt1=t.opt
    copies={tag:Copy(t.ps,opt0,mix("1"+tag,ref,hist),t.cut) for tag in ("00","10","01","11")}
    check=Copy(t.ps,opt0,ref,t.cut)
    a,b=ref[0],hist[0]
    snapshots=[]
    perf={}
    forecasts=[]
    window=cfg["window"]
    assert (t.steps-t.cut)%window==0
    def summary(h):
        assert torch.equal(check.vector(),a)
        snapshots.append(direct(t,copies,a,b,h,initial))
        if h in (0,15,t.steps-t.cut):
            mapping={"base":a,"live":b,"direct":copies["11"].vector(),"frozen":copies["00"].vector()}
            if h==0:
                assert torch.equal(mapping["frozen"],mapping["direct"]) and torch.equal(mapping["direct"],b)
            perf[h]={name:snapshot_eval(t,val) for name,val in mapping.items()}
    summary(0)
    ff,_=features(ref,hist,correction,t.cut,opt0.param_groups[0])
    print("stage",i,1,round(now()-t0,2),flush=True)
    for j,(x,y) in t.batches():
        if j<=t.cut:
            continue
        h=j-t.cut
        write(t.ps,a)
        t.opt=opt0
        t.advance(j,x,y)
        a=flat(t.ps)
        check.step(t.ps)
        for c in copies.values():
            c.step(t.ps)
        s0=state(t.ps,opt0,j) if h%window==0 else None
        write(t.ps,b)
        t.opt=opt1
        t.advance(j,x,y)
        b=flat(t.ps)
        if h%window==0:
            s1=state(t.ps,opt1,j)
            forecasts.append(dict(start=h-window,gram=gram(ff+[b.double()-a])))
            if h<t.steps-t.cut:
                ff,_=features(s0,s1,correction,j,opt0.param_groups[0])
        if h in t.lags:
            summary(h)
    assert all(torch.equal(x,y) for x,y in zip(state(check.params,check.opt,j),s0))
    print("stage",i,2,round(now()-t0,2),flush=True)
    del opt0,opt1,copies,check,ff,s0,s1
    moment=ordinary(t,mix("011",ref,hist),a,ref[0])
    print("stage",i,3,round(now()-t0,2),flush=True)
    # Preserve the same timing of teacher calls in the random control.
    rnd,_,rnd_stats=prefix(t,"random")
    control=ordinary(t,rnd,a,ref[0])
    return dict(i=i,kind=t.kind,order=t.order,seed=t.seed,split="development",verified=True,
                initial=t.initial,steps=t.steps,cut=t.cut,prefix=stats,random_prefix=rnd_stats,
                snapshots=snapshots,scores=perf,windows=forecasts,moments_only=moment,random=control,
                seconds=now()-t0,peak_mib=torch.cuda.max_memory_allocated()/2**20)
