"""Frozen image adaptation used in the previous study, now on development streams."""
import os
import torch
from history import cfg,base
from visions import initialize,ImageStep
from response_optimizer.cifar import epoch


def inventory(books):
    if not books:
        return None
    ans = {}
    for part in ("backbone","head"):
        banks = [v for cb in books[part]["codebooks"].values() for v in cb.frozen_bank]
        assert banks and all(torch.isfinite(v.centroids).all() for v in banks)
        ans[part] = dict(centers=sum(v.centroids.shape[0] for v in banks),
                         tasks=sorted(set(int(v.task_id) for v in banks)))
    return ans


def reference(phase,job,images):
    from __main__ import evaluate
    factory = base.load(deterministic=True)
    from adapter import bytes_of
    model,pos,arm = job
    assert arm==99 and phase["id"]>0
    kind = cfg["models"][model]
    order,seed = phase["pairs"][pos]
    seq = base.Sequence(images,order)
    assert seq.split=="development" and seq.steps*cfg["epochs"]==540
    assert not torch.isin(torch.cat(seq.fit),torch.cat(seq.valid)).any()
    net = initialize(kind,seed,base)
    stages = []
    books = frozen = None
    start = base.now()
    for stage in range(10):
        k=10*stage
        base.expand(net,k,seed)
        snapshot = [p[:k].detach().clone() for p in net.fc.parameters()]
        net.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        opt = ImageStep(net,kind,cfg["reference"],stage,books,factory)
        rates = [float(t["lr"]) for t in opt.inner.opt.param_groups]
        assert rates==cfg["rates"] and opt.inner.deterministic
        loaded = inventory(opt.inner.opt.codebook_state_dict()) if stage else None
        assert loaded==frozen
        t=base.now()
        for ep in range(cfg["epochs"]):
            epoch(net,opt,seq,stage,seed,ep)
        loop=base.now()-t
        assert all(torch.equal(p[:k],old) for p,old in zip(net.fc.parameters(),snapshot))
        t=base.now()
        books = opt.end(540)
        frozen = inventory(books)
        assert all(v["tasks"]==list(range(stage+1)) for v in frozen.values())
        assert all(v["centers"]>(loaded[p]["centers"] if stage else 0) for p,v in frozen.items())
        size=bytes_of(books)
        boundary=base.now()-t
        peak=torch.cuda.max_memory_allocated()
        del opt,snapshot
        net.zero_grad(set_to_none=True)
        scores=evaluate(net,seq,stage)
        stages.append(dict(stage=stage+1,steps=540,frozen=k,loop=loop,boundary=boundary,peak=peak,state=size,
                           rates=rates,loaded=loaded,frozen_centers=frozen,**scores))
        print("stage",*job,stage+1,round(loop,2),round(boundary,2),peak,flush=True)
    return dict(phase=phase["id"],job=job,model=kind,order=order,seed=seed,split=seq.split,
                device=int(os.environ["DEVICE"]),classes=seq.classes.tolist(),elapsed=base.now()-start,stages=stages)
