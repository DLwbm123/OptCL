"""Online rollback based on a current training batch, plus two schedule-matched controls."""
from pathlib import Path
import sys,runpy
import torch
from torch.nn import functional as F
from ledger import Ledger,Controller,flat

src=Path.cwd().parent/"transfer_state_v141"
sys.path.insert(0,str(src))
lib=runpy.run_path(str(src/"train.py"))
Task=lib["Task"]
from engine import now


def branch(t,arm,forced=None):
    t.start()
    base=arm=="base"
    gate=arm=="feedback"
    period=t.cfg["period"]
    if not base:
        hist=Ledger(t.matrices,t.opt)
        ctrl=Controller(t.matrices,t.opt,"teacher",t.cfg["angle"],t.cfg["horizon"],hist)
        t.engine=ctrl
    decisions=[]
    gaps=[]
    assert (forced is not None)==(arm in ("shift","weight"))
    start=now()
    torch.cuda.reset_peak_memory_stats()
    for j,(x,y) in t.batches():
        if j>1 and (j-1)%period==0 and (gate or forced is not None):
            assert hist.n==j-1
            if gate:
                def current():
                    z,target=t.predict(x,y)
                    return F.cross_entropy(z.float(),target)
                a,b=hist.compare(current)
                gap=float(a-b)
                assert abs(gap)<float("inf")
                gaps.append(gap)
                trigger=gap>0
            else:
                trigger=forced[len(decisions)]
            decisions.append(trigger)
            if trigger:
                hist.intervene(arm!="weight")
        turn=not base and (arm!="prefix" or j<=t.cut)
        if turn:
            ctrl.begin(j)
        t.advance(j,x,y,turn=turn)
        if not turn and not base:
            hist.coast(j)
    elapsed=now()-start
    peak=torch.cuda.max_memory_allocated()/2**20
    assert j==t.steps and all(int(t.opt.state[p]["step"])==j for p in t.ps)
    if gate or forced is not None:
        assert len(decisions)==(j-1)//period
    if base:
        scores=t.evaluate()
        audit=scores
        r=p=0.
        stats={}
    else:
        assert hist.n==j
        scores,audit=hist.compare(t.evaluate)
        r,p=float(hist.r.norm()),float(hist.p.norm())
        stats=ctrl.finish()
        assert stats["steps"]==(t.cut if arm=="prefix" else t.steps)
    return dict(scores=scores,audit=audit,stats=stats,decisions=decisions,gaps=gaps,
                r=r,p=p,seconds=elapsed,peak_mib=peak)


def run(i,cfg):
    start=now()
    t=Task(i,cfg)
    arms={}
    print("ready",i,flush=True)
    for n,key in enumerate(cfg["arms"],1):
        times=None
        if key in ("weight","shift"):
            times=arms["feedback"]["decisions"]
            if key=="shift":
                q=len(times)//2
                times=times[q:]+times[:q]
        arms[key]=branch(t,key,times)
        print("stage",i,n,round(arms[key]["seconds"],1),round(now()-start,1),flush=True)
    return dict(i=i,kind=t.kind,order=t.order,seed=t.seed,steps=t.steps,cut=t.cut,split="development",
                initial=t.initial,n_matrix=flat(t.matrices).numel(),arms=arms,seconds=now()-start)


if __name__=="__main__":
    lib["execute"](run)
