"""Paired two-task runs. Only current-task inputs reach MatrixStep."""
import gc
import json
import os
from pathlib import Path
import shutil
import numpy as np
import torch
from torch.nn import functional as F
from engine import MatrixStep, capture, put, root, now, strict
from replay import setup, prior, read, record


def split(task,text,cfg):
    k=cfg["hold_per_class"]["language" if text else "vision"]
    if text:
        by=task.fit[1].reshape(15,80).T
        check=by[:k].flatten().copy()
        matched=by[k:2*k].flatten().copy()
        fit=by[k:].T.flatten().copy()
        assert len(fit)==960 and set(fit).isdisjoint(check) and set(matched)<=set(fit)
        assert set(fit)|set(check)==set(task.fit[1])
        assert not set(task.fit[1])&set(task.valid[1])
        return fit,check,matched
    seq=task.seq
    ix=seq.fit[1]
    labels=seq.lut[seq.train.y[ix]]
    by=torch.stack([ix[labels==c] for c in range(10,20)],1)
    check,matched=by[:k].flatten(),by[k:2*k].flatten()
    fit=ix[~torch.isin(ix,check)]
    assert len(fit)==4200 and len(check)==300 and torch.isin(matched,fit).all()
    assert not torch.isin(ix,seq.valid[1]).any() and not torch.isin(check,fit).any()
    return fit,check,matched


@torch.no_grad()
def guard(task,text,ids):
    if text:
        parts=[task.scores(ids[j:j+60]) for j in range(0,len(ids),60)]
    else:
        with torch.autocast("cuda",dtype=torch.bfloat16):
            parts=[(task.model(x).float(),task.seq.lut[y])
                   for x,y in task.seq.train.batches(ids)]
    z,y=[torch.cat(t) for t in zip(*parts)]
    assert len(y)==len(ids) and torch.isfinite(z).all()
    return dict(n=len(y),correct=int((z.argmax(1)==y).sum()),ce=float(F.cross_entropy(z,y)))


def start(task,text,settings):
    if text:
        task.stage=1
        return torch.optim.AdamW(task.writable,lr=settings["lr"],weight_decay=0.)
    return torch.optim.Adam(task.model.parameters(),lr=settings["lr"])


def train_first(task,text,meta,h):
    if text:
        task.start(0)
        steps=sum(task.epoch(ep) for ep in range(h["epochs"]))
        task.opt=None
    else:
        m=task.model
        prior.expand(m,0,meta["seed"])
        opt=torch.optim.Adam(m.parameters(),lr=h["lr"])
        for ep in range(h["epochs"]):
            prior.epoch(m,opt,task.seq,0,meta["seed"],ep)
        steps=task.seq.steps*h["epochs"]
    assert steps==h["steps"]
    task.model.eval()
    first=prior.evaluate(task,0,text)[0]
    if text:
        task.stage=1
    else:
        prior.expand(task.model,10,meta["seed"])
    return first


def stream(task,text,fit,seed,epochs):
    for ep in range(epochs):
        key=seed*10000+100+ep
        if text:
            order=np.random.default_rng(key).permutation(fit)
            for j in range(0,len(order),32):
                yield order[j:j+32],None
        else:
            for x,y in task.seq.train.batches(fit,key):
                yield x,task.seq.lut[y]


def branch(arm,task,text,panels,params,writable,anchor,meta,h,cfg):
    seed=meta["seed"]
    torch.manual_seed(seed+100)
    fit,check,matched=panels
    steps=cfg["steps"]["language" if text else "vision"]
    put(writable,anchor)
    model=task.model
    if text:
        model.eval()
    else:
        model.train()
        for m in model.modules():
            if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):
                m.eval()
    opt=start(task,text,h)
    def inspect():
        return guard(task,text,matched if arm=="trained" else check)
    runner=MatrixStep(opt,params,writable,anchor,model,cfg,steps,arm,inspect,
                      151936 if text else 10)
    scores={}
    def read_before():
        scores["base" if arm=="base" else "early"]=prior.evaluate(task,1,text)
    last=None
    torch.cuda.reset_peak_memory_stats()
    t=now()
    for x,y in stream(task,text,fit,seed,h["epochs"]):
        opt.zero_grad(set_to_none=True)
        if text:
            loss=task.loss(x)
            def batch():
                return task.scores(x)
        else:
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=F.cross_entropy(model(x)[:,10:],y-10)
            def batch():
                if len(x)==128:
                    return model(x).float(),y
                n=128-len(x)
                return model(torch.cat((last[0][-n:],x))).float(),torch.cat((last[1][-n:],y))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(writable,1.,error_if_nonfinite=True)
        runner.step(batch,read_before)
        last=x,y
    elapsed=now()-t
    assert runner.i==steps and len(runner.log)==(1 if arm=="base" else cfg["turns"])
    assert all(int(opt.state[p]["step"])==steps for p in params)
    if not text:
        for p,v in zip(writable,anchor):
            if p is model.fc.weight or p is model.fc.bias:
                assert torch.equal(p[:10],v[:10])
    else:
        assert all(b.a.size(0)==b.b.size(1)==8 for b in task.blocks)
    model.eval()
    scores["end" if arm=="base" else arm]=prior.evaluate(task,1,text)
    return dict(scores=scores,rotations=runner.log,seconds=elapsed,
                peak_mib=torch.cuda.max_memory_allocated()/2**20,steps=steps)


def run(i,cfg):
    kind=cfg["settings"][(i-1)%3]
    order,seed=cfg["pairs"][(i-1)//3]
    text=kind=="language"
    config=read(root/"transfer_pilot_v130/lock.json")
    config.update(seed=seed,order=order)
    meta=dict(i=i,setting=kind,seed=seed,order=order,split="development")
    h=config["language" if text else "vision"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    task=prior.Text(config).task if text else prior.Vision(config,kind)
    panels=split(task,text,cfg)
    t=now()
    initial=train_first(task,text,meta,h)
    first_seconds=now()-t
    print("ready",i,round(first_seconds,1),flush=True)
    writable=[p for p in task.model.parameters() if p.requires_grad]
    params=[p for n,p in task.model.named_parameters() if p.requires_grad and
            p.ndim in (2,4) and not n.startswith("fc.")]
    assert len(params)==dict(language=32,cnn=20,transformer=49)[kind]
    anchor=capture(writable)
    branches={}
    for arm in cfg["variants"]:
        result=branch(arm,task,text,panels,params,writable,anchor,meta,h,cfg)
        branches[arm]=result
        print("stage",i,len(branches),round(result["seconds"],2),flush=True)
    return dict(**meta,initial=initial,first_seconds=first_seconds,
                panels=list(map(len,panels)),branches=branches,
                anchor_bytes=sum(x.numel()*x.element_size() for x in anchor))


if __name__=="__main__":
    setup()
    cfg=read("lock.json")
    assert __debug__ and cfg["frozen"] and cfg["split"]=="development"
    lane=int(os.environ["LANE"])
    if lane==0:
        record("results/environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_properties(0).name))
    for i in cfg["lanes"][lane]:
        path=Path("results/pair-%02d.json"%i)
        if path.exists():
            r=read(path)
            assert r["i"]==i and list(r["branches"])==cfg["variants"]
            continue
        assert shutil.disk_usage(".").free>4_000_000_000
        assert sum(p.stat().st_size for p in Path(".").rglob("*") if p.is_file())<1_500_000_000
        result=run(i,cfg)
        record(path,result)
        print("complete",i,flush=True)
        gc.collect()
        torch.cuda.empty_cache()
