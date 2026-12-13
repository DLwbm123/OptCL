"""Snapshot the first task's learned displacement; never access that task in a decision."""
from pathlib import Path
import sys,runpy
import numpy as np
import torch
from direction import Direction,Controller,flat,Planes,erosion

src=Path.cwd().parent/"transfer_state_v141"
sys.path.insert(0,str(src))
lib=runpy.run_path(str(src/"train.py"))
shared=lib["shared"]
from engine import now
from replay import prior,read


def persistent(model):
    return [p for name,p in model.named_parameters() if p.requires_grad
            and p.ndim in (2,4) and not name.startswith("fc.")]


class Study(lib["Task"]):
    def __init__(self,i,cfg):
        self.cfg=cfg
        j,k=divmod(i-1,len(cfg["settings"]))
        self.kind=cfg["settings"][k]
        self.order,self.seed=cfg["pairs"][j]
        self.text=self.kind=="language"
        name="language" if self.text else "vision"
        self.steps=cfg["steps"][name]
        self.cut=cfg["cut"][name]
        c=read(src.parent/"transfer_pilot_v130/lock.json")
        c.update(seed=self.seed,order=self.order)
        self.h=c[name]
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.task=prior.Text(c).task if self.text else prior.Vision(c,self.kind)
        self.fit,self.check,self.matched=shared["split"](self.task,self.text,cfg)
        self.model=self.task.model
        original=persistent(self.model)
        init=flat(original)
        self.initial=shared["train_first"](self.task,self.text,dict(seed=self.seed),self.h)
        self.ps=[p for p in self.model.parameters() if p.requires_grad]
        self.matrices=persistent(self.model)
        assert list(map(id,original))==list(map(id,self.matrices))
        assert len(original)==dict(cnn=20,transformer=49,language=32)[self.kind]
        self.anchor=flat(self.ps)
        self.origin=flat(self.matrices)
        self.prior=self.origin-init
        assert self.prior.norm()>0


def branch(t,arm):
    t.start()
    geo=Planes(t.matrices,t.cfg["angle"])
    main=arm not in ("base","radial")
    if main:
        rule=Direction(t.matrices,t.opt,t.prior,t.origin,arm,t.cfg,t.seed)
        ctrl=rule.engine
    elif arm=="radial":
        ctrl=Controller(t.matrices,t.opt,"joint",t.cfg["angle"],t.cfg["horizon"])
    start=now()
    torch.cuda.reset_peak_memory_stats()
    diag=[]
    for j,(x,y) in t.batches():
        if arm!="base":
            ctrl.begin(j)
            before=flat(t.matrices)
        t.advance(j,x,y)
        if main:
            rule.apply(before,j)
        elif arm=="radial":
            ctrl.apply(before,None,j)
        if arm!="base":
            del before
        if j in (t.cut,2*t.cut,t.steps):
            d=flat(t.matrices)-t.origin
            dot=t.prior.double()@d.double()
            diag.append(dict(step=j,erosion=erosion(geo,t.prior,d),norm=float(d.double().norm()),
                     signed=float(dot/t.prior.double().square().sum())))
            del d
    seconds=now()-start
    peak=torch.cuda.max_memory_allocated()/2**20
    assert j==t.steps and all(int(t.opt.state[p]["step"])==j for p in t.ps)
    stats=ctrl.finish() if arm!="base" else {}
    if stats:
        assert stats["steps"]==t.steps and stats["worst"]<=0 and stats["score"]<=0
        assert stats["norm_residual"]<1.e-4
    return dict(seconds=seconds,peak_mib=peak,stats=stats,diag=diag,scores=t.evaluate())


def run(i,cfg):
    start=now()
    t=Study(i,cfg)
    print("ready",i,flush=True)
    arms={}
    for n,name in enumerate(cfg["arms"],1):
        arms[name]=branch(t,name)
        print("stage",i,n,round(arms[name]["seconds"],1),round(now()-start,1),flush=True)
    return dict(i=i,order=t.order,seed=t.seed,split="development",steps=t.steps,kind=t.kind,
        prior=float(t.prior.double().norm()),n_matrix=t.prior.numel(),initial=t.initial,
        arms=arms,seconds=now()-start)


if __name__=="__main__":
    lib["execute"](run)
