"""Same six training branches per stream, one task boundary. No old-data replay."""
from pathlib import Path
import sys,runpy
import torch
from transport import Controller,History,flat

src=Path.cwd().parent/"transfer_state_v141"
sys.path.insert(0,str(src))
lib=runpy.run_path(str(src/"train.py"))
Task=lib["Task"]
from engine import now


def loop(t,arm,anchors):
    t.start()
    origin=flat(t.matrices)
    custom=arm not in ("base","step")
    trace=[]
    hist=History(origin,t.opt.param_groups[0]["betas"][0]) if arm in ("joint","now","teacher") else None
    if custom:
        t.engine=Controller(t.matrices,t.opt,arm,t.cfg["angle"],t.cfg["horizon"],hist)
    torch.cuda.reset_peak_memory_stats()
    start=now()
    drift=[]
    for j,(x,y) in t.batches():
        if custom:
            t.engine.begin(j)
        if arm in ("step","teacher"):
            t.advance(j,x,y,turn=True)
        elif arm=="base":
            t.advance(j,x,y)
        else:
            before=flat(t.matrices)
            t.advance(j,x,y)
            t.engine.apply(before,None,j)
            del before
        if j in (t.cut,t.cut*2,t.steps):
            current=flat(t.matrices)
            drift.append(float((current-origin).double().norm()))
            if arm=="base":
                anchors[j]=current
            if hist is not None:
                trace.append(hist.observe(current,anchors[j],j))
            del current
    elapsed=now()-start
    peak=torch.cuda.max_memory_allocated()/2**20
    assert t.steps==j and all(int(t.opt.state[p]["step"])==j for p in t.ps)
    stats=t.engine.finish() if arm!="base" else {}
    assert not stats or (stats["worst"]<=0 and stats["steps"]==j)
    if custom:
        assert stats["norm_residual"]<1e-4
    return dict(drift=drift,seconds=elapsed,peak_mib=peak,stats=stats,trace=trace,
                scores=t.evaluate())


def run(i,cfg):
    start=now()
    t=Task(i,cfg)
    print("ready",i,flush=True)
    arms={}
    anchors={}
    for pos,arm in enumerate(cfg["arms"],1):
        arms[arm]=loop(t,arm,anchors)
        print("stage",i,pos,round(arms[arm]["seconds"],1),round(now()-start,1),flush=True)
    return dict(i=i,order=t.order,seed=t.seed,kind=t.kind,steps=t.steps,split="development",
                n_matrix=sum(p.numel() for p in t.matrices),arms=arms,initial=t.initial,seconds=now()-start)


if __name__=="__main__":
    lib["execute"](run)
