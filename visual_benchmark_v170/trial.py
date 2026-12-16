"""Run a pinned training loop in a fresh process. Tracking is offline and local."""
import contextlib
import importlib.machinery
import json
import math
import os
import sys
import time
from types import ModuleType,SimpleNamespace
from pathlib import Path

import numpy as np
import torch
from protocol import init,describe
from bridge import Matrix,configure

start=time.monotonic()
stream=sys.stdout


def progress(*msg):
    print(*msg,file=stream,flush=True)


def tensor_bytes(values):
    seen=set()
    storage={}
    def visit(v):
        if id(v) in seen:
            return
        seen.add(id(v))
        if torch.is_tensor(v):
            q=v.untyped_storage()
            storage[(str(v.device),q.data_ptr())]=q.nbytes()
        elif isinstance(v,dict):
            for b in v.values():
                visit(b)
        elif isinstance(v,(tuple,list)):
            for b in v:
                visit(b)
        elif hasattr(v,"__dict__") and not isinstance(v,type):
            visit(vars(v))
    visit(values)
    return sum(storage.values())


class Steps:
    def __init__(self,track,epochs):
        self.track=track
        self.epochs=epochs

    def __iter__(self):
        for epoch in self.epochs:
            self.track.epochs=epoch+1
            if epoch==0 or (epoch+1)%10==0:
                progress("epoch",len(self.track.stages)+1,epoch+1,round(time.monotonic()-start,2))
            yield epoch
            self.track.peak=max(self.track.peak,torch.cuda.max_memory_allocated())

    def set_description(self,*args,**kw):
        pass

    set_postfix=set_description


class Run:
    def __init__(self,job,rule):
        self.job=job
        self.rule=rule
        self.stages=[]
        self.bank=None
        self.opt=None
        self.peak=0
        self.final=None
        self.sent=None

    def logger(self):
        mod=ModuleType("wandb")
        mod.__spec__=importlib.machinery.ModuleSpec("wandb",loader=None)
        mod.init=mod.finish=mod.Histogram=mod.define_metric=lambda *args,**kw:None
        mod.config=SimpleNamespace(update=lambda *args,**kw:None)
        mod.log=self.log
        return mod

    def log(self,record,**kw):
        if "final/acc_full" in record:
            self.final={k:float(v) for k,v in record.items() if k.startswith(("cl/","final/")) and isinstance(v,(float,int,np.number))}
            return
        i=len(self.stages)
        prefix=f"task_summary/task_{i}/"
        if prefix+"time_s" not in record:
            return
        torch.cuda.synchronize()
        self.peak=max(self.peak,torch.cuda.max_memory_allocated())
        data=dict(stage=i+1,epochs=self.epochs,steps=self.calls,secs=float(record[prefix+"time_s"]),
                  rates=self.rates,all=[float(record[prefix+"acc_on_t"+str(j)]) for j in range(i+1)])
        if self.job[0]==2:
            data["masked"]=[float(record[prefix+"til_acc_on_t"+str(j)]) for j in range(i+1)]
            data["selected_epoch"]=self.best_epoch
        if i:
            data.update(ap=float(record["cl/avg_acc"]),af=float(record["cl/forgetting"]))
            assert abs(data["ap"]-sum(data["all"])/(i+1))<1e-7
        assert all(math.isfinite(x) and 0<=x<=1 for x in data["all"]+data.get("masked",[]))
        assert self.calls==self.epochs*self.batches and self.calls>32
        assert all(torch.isfinite(p).all() for p in self.model.parameters())
        self.stages.append(data)
        self.boundary_start=time.monotonic()
        if self.job[-1]:
            data.update(self.opt.finish())
            self.close()

    def close(self):
        torch.cuda.synchronize()
        self.peak=max(self.peak,torch.cuda.max_memory_allocated())
        z=self.stages[-1]
        z.update(exit_s=time.monotonic()-self.boundary_start,peak=self.peak)
        progress("stage",z["stage"],z["epochs"],z["steps"],round(z["secs"],2),round(z["exit_s"],2),self.peak)

    def build(self,model,cfg,saved_codebooks=None,task_id=0):
        assert task_id==len(self.stages)
        self.model=model
        self.epochs=self.calls=self.best_epoch=0
        self.best_loss=float("inf")
        self.batches=math.ceil(self.info["train"][task_id]/cfg.batch_size)
        if self.job[-1]:
            self.opt=Matrix(model,self.task,self,task_id,self.bank)
        else:
            assert saved_codebooks is self.sent
            self.sent=None
            self.opt=self.process(model,cfg,saved_codebooks=saved_codebooks,task_id=task_id)
            send=self.opt.codebook_state_dict
            def snapshot():
                records=send()
                assert records and records["backbone"]
                self.sent=records
                n=tensor_bytes(records)
                assert n>0 and len(self.stages)==task_id+1
                self.stages[-1].update(history=n)
                if hasattr(self.opt,"memory_bytes"):
                    self.stages[-1]["upstream_memory"]=int(self.opt.memory_bytes())
                self.close()
                return records
            self.opt.codebook_state_dict=snapshot
        self.rates=[float(x["lr"]) for x in self.opt.param_groups]
        step=self.opt.step
        def update(*args,**kwargs):
            value=step(*args,**kwargs)
            self.calls+=1
            return value
        self.opt.step=update
        return self.opt

    def run(self):
        cfg,module,runner=init(self.job,self.logger())
        b=self.job[0]
        self.process=runner.get_optimizer
        runner.get_optimizer=self.build
        runner.tqdm=lambda epochs,**kw:Steps(self,epochs)
        factory=runner.TASKS[cfg.task]
        def make(*args,**kwargs):
            task=self.task=factory(*args,**kwargs)
            self.info=describe(task,self.job)
            if b==2:
                valid=task.valid_loss
                def observe(*args,**kwargs):
                    loss=float(valid(*args,**kwargs))
                    assert math.isfinite(loss)
                    if loss<self.best_loss:
                        self.best_loss=loss
                        self.best_epoch=self.epochs
                    if self.job[-1]:
                        self.opt.validation(loss)
                    return loss
                task.valid_loss=observe
            return task
        runner.TASKS[cfg.task]=make
        runner.main(cfg)
        assert self.final is not None and len(self.stages)==[4,5,10,10][b]
        assert all(t.get("history",0)>0 and t["peak"]>0 for t in self.stages)
        if b!=2:
            assert all(t["epochs"]==cfg.n_epochs for t in self.stages)
        return dict(job=self.job,rule=self.rule,info=self.info,stages=self.stages,metrics=self.final,
                    gpu=int(os.environ["DEVICE"]),elapsed=time.monotonic()-start)


def main():
    plan=json.loads(Path("plan.json").read_text())
    idx=int(os.environ["ROW"])
    if idx>=66:
        plan=json.loads(Path("supplement.json").read_text())
    job=plan["jobs"][idx-plan.get("start_id",0)]
    assert plan["frozen"] and plan["source"]=="59a769f53c781c7ce5351551b1a4e948f6ca1619"
    rule="reference"
    if job[-1]:
        choice=json.loads(Path("selection.json").read_text())
        assert choice["arm"] in (2,4,5) and choice["frozen"]
        rule={2:"inside",4:"path",5:"joint"}[choice["arm"]]
        assert rule==choice["rule"]
    dst=Path(f"results/run-{idx}.json")
    assert not dst.exists() and int(os.environ["DEVICE"]) in (5,6)
    progress("start",idx)
    with open(os.devnull,"w") as f,contextlib.redirect_stdout(f):
        configure("development")
        result=Run(job,rule).run()
    tmp=dst.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dst)
    progress("done",idx,round(time.monotonic()-start,2))


if __name__=="__main__":
    main()
