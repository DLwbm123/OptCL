"""Two architectures x two orders x two seeds. Complete records only."""
from pathlib import Path
import fcntl
import os
import gc
import json
import torch

from history import (MultiStep, AllExits, configure, first_step, transition,
                     cfg, base, root)
from response_optimizer.cifar import epoch


from visions import initialize,ImageStep
out = Path("results")


def inventory(books):
    if not books:
        return None
    result = {}
    for part in ("backbone","head"):
        banks = [v for cb in books[part]["codebooks"].values() for v in cb.frozen_bank]
        assert banks and all(torch.isfinite(v.centroids).all() for v in banks)
        result[part] = dict(centers=sum(v.centroids.shape[0] for v in banks),
                            tasks=sorted(set(int(v.task_id) for v in banks)))
    return result


@torch.no_grad()
def evaluate(net,seq,stage):
    _,logits,y = seq.evaluate(net,stage)
    n = len(seq.valid[stage])
    rows = base.score(logits,y)
    counts = [{key:round(value*n/100) for key,value in row.items()} for row in rows]
    assert len(rows)==stage+1 and logits.shape==((stage+1)*n,(stage+1)*10)
    extra = {}
    if stage==9:
        pred = logits.argmax(1)
        target = y//10
        hits = torch.bincount(y[pred==y],minlength=100)
        confusion = torch.bincount(target*10+pred//10,minlength=100).reshape(10,10)
        extra = dict(class_hits=hits.tolist(),confusion=confusion.tolist())
        assert all(sum(extra["class_hits"][i*10:i*10+10])==r["seen"] for i,r in enumerate(counts))
        assert all(n-extra["confusion"][i][i]==r["cross"] for i,r in enumerate(counts))
    return counts,extra


def trajectory(seq,seed,arm,reference,index,kind):
    from adapter import bytes_of
    specific = cfg[seq.split]
    own = arm==cfg["primary"]
    assert own or arm==cfg["reference"]
    net = initialize(kind,seed,base)
    history = books = frozen = None
    stages = []
    started = base.now()
    for stage in range(10):
        k = 10*stage
        base.expand(net,k,seed)
        snapshot = [p[:k].detach().clone() for p in net.fc.parameters()]
        net.zero_grad(set_to_none=True)
        assert len(seq.fit[stage])==specific["size_train"]
        assert len(seq.valid[stage])==specific["size_eval"]
        assert seq.steps*cfg["epochs"]==specific["updates"]
        torch.cuda.reset_peak_memory_stats()
        step_seed = seed+cfg["sketch_stride"]*max(0,stage-1)
        details = {}
        if not own:
            opt = ImageStep(net,kind,arm,stage,books,reference)
            rates = [float(t["lr"]) for t in opt.inner.opt.param_groups]
            assert rates==cfg["rates"] and opt.inner.deterministic
            loaded = inventory(opt.inner.opt.codebook_state_dict()) if stage else None
            assert loaded==frozen
        elif stage==0:
            opt = first_step(net,seed)
        else:
            opt = MultiStep(net,step_seed,history.left,AllExits(net,history,step_seed,stage))
            initial = opt.signatures()
        start = base.now()
        for ep in range(cfg["epochs"]):
            epoch(net,opt,seq,stage,seed,ep)
        train = base.now()-start
        assert all(torch.equal(p[:k],q) for p,q in zip(net.fc.parameters(),snapshot))
        before = base.now()
        probes = 0
        if own:
            if stage:
                details["checks"] = opt.verify(initial)
                assert details["checks"]["previous_turn_error"]<1e-4
                del initial
            if stage<9:
                history = transition(net,seq,stage,seed,opt,history)
                probes = 96
            size = history.nbytes
            details["state_count"] = history.tasks
        else:
            books = opt.end(specific["updates"])
            frozen = inventory(books)
            assert all(r["tasks"]==list(range(stage+1)) for r in frozen.values())
            assert all(v["centers"]>(loaded[p]["centers"] if stage else 0) for p,v in frozen.items())
            details.update(rates=rates,frozen=frozen,loaded=loaded)
            size = bytes_of(books)
        boundary = base.now()-before
        peak = torch.cuda.max_memory_allocated()
        del opt,snapshot
        net.zero_grad(set_to_none=True)
        counts,extra = evaluate(net,seq,stage)
        stages.append(dict(stage=stage,n_train=len(seq.fit[stage]),steps=specific["updates"],
                           frozen_rows=k,counts=counts,loop_seconds=train,boundary_seconds=boundary,
                           seconds=train+boundary,probes=probes,bytes=size,peak_allocated=peak,**details))
        print("stage",index,stage+1,specific["updates"],round(train,1),round(boundary,1),size,flush=True)
    assert len(stages)==10 and len(extra)==2
    return dict(arm=arm,model=kind,order=seq.order,seed=seed,classes=seq.classes.tolist(),split=seq.split,
                stages=stages,wall_seconds=base.now()-started,**extra)


def run():
    assert json.loads((out/"check.json").read_text())["gate"]=="pass"
    configure("official")
    reference = base.load(deterministic=True)
    inputs = base.Images("train")
    test = base.Images("test")
    names = (cfg["primary"],cfg["reference"])
    device = int(os.environ["DEVICE"])
    assert device in (5,6)
    for model,pos in cfg["queue"]:
        pair = 4*model+pos
        group = cfg["models"][model]
        order,seed = cfg["official"]["pairs"][pos]
        with Path(f"unit{pair}.lock").open("a+") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            pin = Path(f"unit{pair}.pin")
            if pin.exists() and int(pin.read_text())!=device:
                continue
            if not pin.exists():
                pin.write_text(str(device))
            seq = base.Sequence(inputs,order,test)
            assert seq.split=="official"
            for code in cfg["arms_by_pair"][pos]:
                file = f"record-{pair}-{code}.json"
                if (out/file).exists():
                    assert 0<(out/file).stat().st_size<cfg["bounds"]["records"]
                    continue
                print("begin",pair,code,flush=True)
                result = trajectory(seq,seed,names[code],reference,code,group)
                result["device"] = device
                base.write(file,result)
                del result
                gc.collect()
                torch.cuda.empty_cache()
                print("complete",pair,code,flush=True)
    print("done",flush=True)


if __name__=="__main__":
    run()
