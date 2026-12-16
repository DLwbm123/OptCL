"""Independent, idempotent trajectories. Outputs are aggregate counts and diagnostics."""
import fcntl
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from backend import (base,cfg,configure,initialize,ImageStep,Images,Sequence,epoch,inventory)
from streams import Domains,layout,leave,predict
from stepper import Update

out=Path("results")


def reference_factory(seq,fixed):
    factory=base.load(deterministic=True)
    if not fixed:
        return factory
    from adapter import Reference
    upstream=__import__("worker" if (Path(os.environ["BASE"])/"worker.py").exists() else "job")
    config=SimpleNamespace(get_optimizer=upstream.get_optimizer,
                           get_fogo_config=lambda:upstream.get_fogo_config(seq.names))
    def build(model,stage,arm,books):
        return Reference(model,stage,arm,books,config,deterministic=True)
    return build


def run(phase,job,images):
    m,p,a=job
    fixed=phase["data"]=="domains"
    order,seed=phase["pairs"][p]
    rule=phase["arms"][str(a)]
    kind=cfg["models"][m]
    if fixed:
        seq=Domains(phase["split"],order)
        tasks=4
    else:
        seq=Sequence(images,order)
        assert seq.split=="development" and seq.evalset is images
        assert not torch.isin(torch.cat(seq.fit),torch.cat(seq.valid)).any()
        tasks=10
    reference=rule=="reference"
    if reference:
        builder=reference_factory(seq,fixed)
        from adapter import bytes_of
    net=initialize(kind,seed,base)
    if fixed:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+27)
            head=torch.nn.Linear(net.fc.in_features,7)
            torch.nn.init.kaiming_uniform_(head.weight,nonlinearity="linear")
            torch.nn.init.zeros_(head.bias)
        net.fc=head.cuda()
        identities=tuple(id(z) for z in net.parameters())
    stages=[]
    bank=books=frozen=None
    start=base.now()
    for stage in range(tasks):
        if fixed:
            seq.enter(stage)
            assert tuple(id(z) for z in net.parameters())==identities
            k=0
        else:
            k=10*stage
            base.expand(net,k,seed)
        steps=seq.steps*cfg["epochs"]
        cfg["steps"]=[steps,steps]
        saved=[z[:k].detach().clone() for z in net.fc.parameters()]
        old=net.fc.weight.detach().clone()
        net.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        t=base.now()
        if reference:
            opt=ImageStep(net,kind,"fogo",stage,books,builder)
            assert opt.inner.deterministic
            rates=[float(v["lr"]) for v in opt.inner.opt.param_groups]
            assert rates==cfg["rates"],rates
            loaded=inventory(opt.inner.opt.codebook_state_dict()) if stage else None
            assert loaded==frozen
        else:
            assert stage==0 or bank.tasks==stage
            opt=Update(net,layout(net,fixed),bank,stage,seed+cfg["sketch_stride"]*max(0,stage-1),
                       rule,stage<tasks-1)
        setup=base.now()-t
        t=base.now()
        for ep in range(cfg["epochs"]):
            if fixed:
                seq.epoch(net,opt,stage,seed,ep)
            else:
                epoch(net,opt,seq,stage,seed,ep)
        loop=base.now()-t
        assert all(torch.equal(z[:k],v) for z,v in zip(net.fc.parameters(),saved))
        assert not torch.equal(net.fc.weight[k:],old[k:])
        core=dict(stage=stage+1,steps=steps,frozen=k,nparam=sum(u.numel() for u in net.parameters()))
        if not reference:
            core["checks"]=opt.verify(steps)
        t=base.now()
        if reference:
            books=opt.end(steps)
            frozen=inventory(books)
            assert all(v["tasks"]==list(range(stage+1)) for v in frozen.values())
            assert all(v["centers"]>(loaded[key]["centers"] if stage else 0) for key,v in frozen.items())
            size=bytes_of(books)
            core.update(loaded=loaded,centers=frozen,rates=rates)
        else:
            if stage<tasks-1:
                bank=leave(net,seq,stage,seed,opt,fixed)
                assert bank.tasks==stage+1
            size=bank.nbytes
        boundary=base.now()-t
        peak=torch.cuda.max_memory_allocated()
        del opt,old,saved
        net.zero_grad(set_to_none=True)
        if fixed:
            del seq.current
            result=seq.evaluate(net,stage)
        else:
            result=predict(net,seq,stage)
        stages.append(dict(**core,setup=setup,loop=loop,boundary=boundary,state=size,peak=peak,**result))
        print("stage",*job,stage+1,round(loop,2),round(boundary,2),peak,flush=True)
    return dict(phase=phase["id"],job=job,model=kind,rule=rule,data=phase["data"],split=seq.split,
                order=order,seed=seed,sequence=seq.names if fixed else seq.classes.tolist(),
                gpu=int(os.environ["DEVICE"]),stages=stages,elapsed=base.now()-start)


def main():
    configure("development")
    n=int(os.environ["ROUND"])
    phase=json.loads(Path(f"phase{n}.json").read_text())
    assert n==phase["id"] and phase["frozen"]
    assert json.loads((out/f"check-{n}.json").read_text())["gate"]=="pass"
    plan=phase["slots"][os.environ["SLOT"]]
    assert int(os.environ["DEVICE"])==plan["gpu"] in (5,6)
    images=Images("train") if phase["data"]=="classes" else None
    for job in plan["work"]:
        tag="run-"+"-".join(map(str,[n]+job))
        with Path(tag+".lock").open("a+") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if (out/(tag+".json")).exists():
                r=json.loads((out/(tag+".json")).read_text())
                assert r["phase"]==n and r["job"]==job
                assert len(r["stages"])==(4 if phase["data"]=="domains" else 10)
                continue
            assert len(list(out.glob("run-*.json")))<cfg["bounds"]["max_runs"]
            print("start",n,*job,flush=True)
            data=run(phase,job,images)
            base.write(tag+".json",data)
            del data
            gc.collect()
            torch.cuda.empty_cache()
            print("done",n,*job,flush=True)
    print("complete",flush=True)


if __name__=="__main__":
    main()
