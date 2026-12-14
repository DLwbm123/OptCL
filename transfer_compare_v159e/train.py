"""Matched two-task comparison on the v159d data stream. No endpoint search."""
from contextlib import redirect_stdout
from pathlib import Path
import gc
import io
import json
import os
import runpy
import sys
import torch
import transformers

root=Path(__file__).resolve().parent.parent
previous=root/"transfer_boundary_v159"
sys.path.insert(0,str(previous))
flow=runpy.run_path(str(previous/"train.py"))
source=flow["source"]
shared=flow["shared"]
prior=source["prior"]
read,record,now=[source[k] for k in ("read","record","now")]


def setup():
    source["setup"]()
    cfg=read("lock.json")
    frozen=read(root/cfg["reuse"]/"lock.json")
    ref=read(root/"transfer_spectrum_v134"/"lock.json")
    assert __debug__ and cfg["frozen"] and cfg["split"]=="development"
    assert cfg["reference"]==ref["commit"] and cfg["lr"]==ref["lr"]
    assert cfg["arms"]==ref["arms"][1:] and cfg["primary"]==frozen["gate"]["primary"]
    for k in ("settings","pairs","hold_per_class","steps","cut","angle","lags","cohorts"):
        assert cfg[k]==frozen[k]
    assert sorted(i for lane in cfg["lanes"] for i in lane)==list(range(1,73))
    return cfg,prior.load(deterministic=True)


def finish(arm,opt,text,ps,n):
    from adapter import bytes_of
    if not text and arm!="adam":
        assert opt.inner.steps==n
    if arm=="fogo":
        if text:
            assert all("B" in opt.state[p] and "B_fast" in opt.state[p] for p in ps)
            opt.freeze_task_centroids()
            books=opt.codebook_state_dict()
            assert sum(len(s.frozen_bank) for s in books["codebooks"].values())>0
        else:
            books=opt.inner.end(expected_steps=n)
        assert bytes_of(books)>0
        return books,bytes_of(books)
    if arm=="muon":
        inner=opt if text else opt.inner.opt
        assert all("momentum_buffer" in inner.state[p] for p in ps)
    else:
        assert all(int(opt.state[p]["step"])==n for p in ps)
    return None,0


def run_pair(i,arm,cfg,reference):
    torch.cuda.reset_peak_memory_stats()
    start=now()
    kind=cfg["settings"][(i-1)%len(cfg["settings"])]
    mode="language" if kind=="language" else "vision"
    sizes=[]
    rates=[]
    books=None

    def make(task,text,stage,default):
        assert (books is not None)==(arm=="fogo" and stage==1)
        if arm=="adam":
            opt=default
        elif text:
            opt=prior.language_step(task,arm,cfg["lr"]["text"],stage,books)
        else:
            opt=prior.ImageStep(task.model,kind,arm,stage,books,reference)
        assert opt is not None
        rates.append([float(pg["lr"]) for pg in opt.param_groups])
        return opt

    def first(task,text,meta,h):
        nonlocal books
        model=task.model
        if text:
            task.start(0)
            task.opt=opt=make(task,text,0,task.opt)
            n=sum(task.epoch(ep) for ep in range(h["epochs"]))
            ps=list(task.writable)
        else:
            prior.expand(model,0,meta["seed"])
            default=torch.optim.Adam(model.parameters(),lr=h["lr"]) if arm=="adam" else None
            opt=make(task,text,0,default)
            for ep in range(h["epochs"]):
                prior.epoch(model,opt,task.seq,0,meta["seed"],ep)
            n=task.seq.steps*h["epochs"]
            ps=[p for name,p in model.named_parameters() if p.ndim in (2,4) and not name.startswith("fc.")]
        assert n==cfg["first_steps"][mode]==h["steps"]
        books,size=finish(arm,opt,text,ps,n)
        sizes.append(size)
        model.eval()
        initial=prior.evaluate(task,0,text)[0]
        if text:
            task.opt=None
            task.stage=1
        else:
            prior.expand(model,10,meta["seed"])
        return initial

    with redirect_stdout(io.StringIO()):
        t=source["Task"](i,cfg,first_trainer=first)
    assert t.kind==kind and [t.order,t.seed]==cfg["pairs"][(i-1)//3]
    old=shared["oldrun"]["columns"](t)
    new=t.task.by_order[15:30].sort().values if t.text else old+10
    if t.text:
        del t.task.panel_ids
    else:
        previous_rows=[p[:10].detach().clone() for p in t.model.fc.parameters()]
    valid=(t.task.valid if t.text else t.task.seq.valid)[1]
    assert set(t.fit.tolist()).isdisjoint(t.check.tolist())
    assert set(valid.tolist()).isdisjoint(t.check.tolist()) and set(valid.tolist()).isdisjoint(t.fit.tolist())
    assert (len(t.fit),len(t.check),len(valid))==((960,240,300) if t.text else (4200,300,500))
    middle=now()
    print("phase",i,1,round(middle-start,1),flush=True)
    with redirect_stdout(io.StringIO()):
        t.start()
        t.opt=make(t.task,t.text,1,t.opt)
        for j,(x,y) in t.batches():
            t.advance(j,x,y)
        assert j==t.steps==cfg["steps"][mode]
        _,size=finish(arm,t.opt,t.text,t.matrices,j)
        sizes.append(size)
        if t.text:
            assert all(not p.requires_grad and p._version==v for p,v in t.task.frozen)
        else:
            assert all(torch.equal(p[:10],r) for p,r in zip(t.model.fc.parameters(),previous_rows))
        del t.opt
        sealed=now()
        halves=t.check[:len(t.check)//2],t.check[len(t.check)//2:]
        flow["pin_width"](t,halves[0])
        scores=shared["evaluate"](t,{"base":flow["flat"](t.matrices)},halves,old,new)["base"]
    keep=("n","correct","within","restricted","outside","other","cross","ce")
    panels={key:{k:scores[key][k] for k in keep} for key in ("old","new")}
    for s in panels.values():
        assert 0<=s["correct"]<=min(s["within"],s["cross"])<=s["n"]==len(valid)
    return dict(i=i,kind=kind,order=t.order,seed=t.seed,arm=arm,split=cfg["split"],
        initial=t.initial,panels=panels,book_bytes=sizes,rates=rates,steps=[cfg["first_steps"][mode],j],
        fit=len(t.fit),held=len(t.check),first_seconds=middle-start,second_seconds=sealed-middle,
        seconds=now()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)


def execute():
    lane=int(os.environ["LANE"])
    cfg,reference=setup()
    for x in range(3):
        assert read(f"results/check-{x}.json")["passed"]
    if lane==0:
        record("results/environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_properties(0).name,transformers=transformers.__version__))
    for job in cfg["lanes"][lane]:
        ix,a=divmod(job-1,2)
        i,arm=ix+1,cfg["arms"][a]
        f=Path(f"results/pair-{job:02d}.json")
        if f.exists():
            prev=read(f)
            assert prev["i"]==i and prev["arm"]==arm
            assert [prev["order"],prev["seed"]]==cfg["pairs"][ix//3]
            continue
        assert sum(p.stat().st_size for p in Path(".").rglob("*") if p.is_file())<cfg["guard_bytes"]
        print("ready",job,flush=True)
        result=run_pair(i,arm,cfg,reference)
        result["job"]=job
        record(str(f),result)
        print("complete",job,round(result["seconds"],1),flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    execute()
