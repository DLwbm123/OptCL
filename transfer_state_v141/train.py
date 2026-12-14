"""State transplants and impulse release, no persistent checkpoints or test data."""
import gc
import os
import sys
import shutil
import runpy
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from state import state,restore,mix,features,flat,write,observe,gram

root=Path.cwd().parent
sys.path[:0]=[str(root/"transfer_online_v138"),str(root/"transfer_step_v139")]
shared=runpy.run_path(str(root/"transfer_online_v138/train.py"))
from engine import capture,put,now
from replay import prior,setup,read,record
from turn import Proposal


class Task:
    def __init__(self,i,cfg,first_trainer=None):
        self.cfg=cfg
        g,k=divmod(i-1,len(cfg["settings"]))
        self.kind=cfg["settings"][k]
        self.order,self.seed=cfg["pairs"][g]
        self.text=self.kind=="language"
        name="language" if self.text else "vision"
        self.steps=cfg["steps"][name]
        self.cut=cfg["cut"][name]
        self.lags=sorted(set(cfg["lags"]+[self.steps-self.cut]))
        c=read(root/"transfer_pilot_v130/lock.json")
        c.update(seed=self.seed,order=self.order)
        self.h=c[name]
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.task=prior.Text(c).task if self.text else prior.Vision(c,self.kind)
        self.fit,self.check,self.matched=shared["split"](self.task,self.text,cfg)
        train_first=shared["train_first"] if first_trainer is None else first_trainer
        self.initial=train_first(self.task,self.text,dict(seed=self.seed),self.h)
        model=self.model=self.task.model
        self.ps=[p for p in model.parameters() if p.requires_grad]
        self.matrices=[p for n,p in model.named_parameters() if p.requires_grad and
                       p.ndim in (2,4) and not n.startswith("fc.")]
        assert len(self.matrices)==dict(cnn=20,transformer=49,language=32)[self.kind]
        self.anchor=flat(self.ps)
        ids=set(map(id,self.matrices))
        self.mask=flat([torch.full_like(p,id(p) in ids,dtype=torch.bool) for p in self.ps])

    def start(self,s=None):
        torch.manual_seed(self.seed+100)
        self.model.train(not self.text)
        if not self.text:
            for layer in self.model.modules():
                if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):
                    layer.eval()
        self.opt=shared["start"](self.task,self.text,self.h)
        if s is None:
            write(self.ps,self.anchor)
        else:
            restore(self.ps,self.opt,s,self.cut)
            assert all(torch.equal(a,b) for a,b in zip(s,state(self.ps,self.opt,self.cut)))
        self.engine=Proposal(self.matrices,self.cfg["angle"],"step",self.seed)

    def batches(self):
        return enumerate(shared["stream"](self.task,self.text,self.fit,self.seed,self.h["epochs"]),1)

    def evaluate(self):
        flags=[(m,m.training) for m in self.model.modules()]
        try:
            return prior.evaluate(self.task,1,self.text)
        finally:
            for m,v in flags:
                m.training=v

    def predict(self,x,y):
        if self.text:
            return self.task.scores(x)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            return self.model(x),y

    @torch.no_grad()
    def teacher(self,x,y):
        live=flat(self.ps)
        try:
            write(self.ps,self.anchor)
            z,_=self.predict(x,y)
            return (z if self.text else z[:,:10]).float().softmax(-1)
        finally:
            write(self.ps,live)

    def advance(self,j,x,y,turn=False,ledger=None,split=False):
        self.opt.zero_grad(set_to_none=True)
        if turn:
            teacher=self.teacher(x,y)
        z,t=self.predict(x,y)
        loss=F.cross_entropy(z.float(),t) if self.text else F.cross_entropy(z[:,10:].float(),t-10)
        if turn:
            a=-(z.float().log_softmax(-1)[:,:teacher.size(1)]*teacher).sum(-1).mean()
            proxy=torch.autograd.grad(a,self.matrices,retain_graph=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.ps,1.,error_if_nonfinite=True)
        if turn:
            before=capture(self.matrices)
        self.opt.step()
        if not turn:
            return
        raw=flat(self.ps) if ledger is not None or split else None
        self.engine.apply(before,proxy,j)
        if ledger is not None:
            delta=flat(self.ps).double()-raw
            ledger[0].add_(delta)
            ledger[1].add_(delta@delta)
        return raw


def run(i,cfg):
    torch.cuda.reset_peak_memory_stats()
    started=now()
    t=Task(i,cfg)
    print("ready",i,flush=True)
    cut=t.cut
    t.start()
    for j,(x,y) in t.batches():
        raw=t.advance(j,x,y,turn=j==cut,split=j==cut)
        if j==cut:
            break
    impulse=state(t.ps,t.opt,cut)
    ref=(raw,impulse[1],impulse[2])
    pulse=impulse[0].double()-raw
    assert pulse.norm()>0 and t.engine.finish()["changed"]==1
    t.start()
    ledger=[torch.zeros_like(raw,dtype=torch.float64),torch.zeros((),device="cuda",dtype=torch.float64)]
    for j,(x,y) in t.batches():
        t.advance(j,x,y,True,ledger)
        if j==cut:
            break
    history=state(t.ps,t.opt,cut)
    prefix=t.engine.finish()
    feat,residual=features(ref,history,ledger[0],cut,t.opt.param_groups[0])
    assert feat[0].norm()>0 and ledger[1]>0
    bases={}
    ends=[]
    outputs={}
    prediction={}
    for code in cfg["arms"]:
        src=impulse if code=="impulse" else history if code=="continue" else mix(code,ref,history)
        t.start(src)
        rows=[]
        def measure(lag,s):
            if code=="000":
                bases[lag]=s
            d=pulse if code=="impulse" else feat[0]
            obs=observe(s,bases[lag],d,t.mask,t.anchor)
            if code=="111":
                prediction[lag]=gram(feat+[s[0].double()-bases[lag][0]])
            if lag==t.lags[-1] and len(code)==3:
                ends.append(s[0].double()-bases[lag][0])
            if lag==t.lags[-1] or (lag in (0,15) and code in ("000","111","impulse","continue")):
                obs["scores"]=t.evaluate()
            rows.append(dict(lag=lag,**obs))
        measure(0,src)
        for j,(x,y) in t.batches():
            if j<=cut:
                continue
            t.advance(j,x,y,turn=code=="continue")
            lag=j-cut
            if lag in t.lags:
                measure(lag,state(t.ps,t.opt,j))
        assert j==t.steps and [x["lag"] for x in rows]==t.lags
        outputs[code]=rows
        if code=="continue":
            suffix=t.engine.finish()
        print("stage",i,len(outputs),round(now()-started,1),flush=True)
    return dict(i=i,order=t.order,seed=t.seed,kind=t.kind,cut=cut,steps=t.steps,
                split="development",initial=t.initial,prefix=prefix,suffix=suffix,
                impulse=float(pulse.norm()),energy=float(ledger[1]),residual=residual,
                forecasts=prediction,endpoint_gram=gram(ends[1:]),trajectories=outputs,
                seconds=now()-started,peak_mib=torch.cuda.max_memory_allocated()/2**20)


def execute(fn):
    setup()
    cfg=read("lock.json")
    assert __debug__ and cfg["frozen"] and cfg["split"]=="development"
    lane=int(os.environ["LANE"])
    if lane==0:
        record("results/environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_properties(0).name))
    for i in cfg["lanes"][lane]:
        p=Path("results/pair-%02d.json"%i)
        if p.exists():
            saved=read(p)
            assert saved["i"]==i and saved["split"]=="development"
            continue
        assert shutil.disk_usage(".").free>4_000_000_000
        assert sum(f.stat().st_size for f in Path(".").rglob("*") if f.is_file())<1_500_000_000
        record(p,fn(i,cfg))
        print("complete",i,flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    execute(run)
