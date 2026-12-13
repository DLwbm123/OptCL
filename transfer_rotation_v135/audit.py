"""Offline intervention. No optimizer steps, no training on development examples."""
import gc
import os
from pathlib import Path
from itertools import product
import torch
from torch.nn import functional as F
from replay import setup, read, root, prior, reference, now, record, check_space
from response_optimizer.cifar import strict
from rotate import directions, apply


def add_effective_delta(block, leaf):
    # Add D' - D to the original path BEFORE the single BF16 cast.
    def forward(x):
        base = block.base(x)
        original = F.linear(F.linear(x.float(),block.a),block.b) * block.scale
        return base + (original + F.linear(x.float(),leaf)).to(base.dtype)
    block.forward = forward


def panel(task, text):
    if text:
        ids = task.fit[0].reshape(15,80)
        for j in range(4):
            yield task.loss(ids[:,j].copy())
    else:
        fit = task.seq.fit[0]
        labels = task.seq.lut[task.seq.train.y[fit]]
        ids = torch.stack([fit[labels==c][:4] for c in range(10)])
        for j in range(4):
            x,y = next(task.seq.train.batches(ids[:,j]))
            yield F.cross_entropy(task.model(x).float(),task.seq.lut[y])


def mean_gradient(task, text, leaves):
    accum = [torch.zeros_like(p) for p in leaves]
    for loss in panel(task,text):
        for x,y in zip(accum,torch.autograd.grad(loss,leaves)):
            x.add_(y,alpha=.25)
    return [x.reshape(len(x),-1) for x in accum]


def load_task(r):
    kind = r["setting"]
    text = kind == "language"
    prev = read(root/"transfer_pilot_v130"/"lock.json")
    prev.update(seed=r["seed"],order=r["order"])
    torch.manual_seed(r["seed"])
    task = prior.Text(prev).task if text else prior.Vision(prev,kind)
    leaves = []
    if text:
        for block in task.blocks:
            leaf = torch.zeros((len(block.b),block.a.shape[1]),device="cuda",requires_grad=True)
            leaves.append(leaf)
            add_effective_delta(block,leaf)
    else:
        leaves = [p for name,p in task.model.named_parameters()
                  if not name.startswith("fc.") and p.ndim in (2,4)]
    return task,text,leaves


@torch.no_grad()
def restore(task, text, leaves, state, g):
    if text:
        task.stage = g
    else:
        prior.expand(task.model,10*g,task.seed)
    params = {n:p for n,p in task.model.named_parameters() if p.requires_grad}
    assert params.keys()==state.keys()
    for name,p in params.items():
        p.copy_(state[name])
    task.model.eval()
    if text:
        return [b.scale*(b.b.double()@b.a.double()) for b in task.blocks]
    return [p.detach().reshape(len(p),-1).double() for p in leaves]


@strict()
def audit(i,cfg):
    t = now()
    expected = reference(i)
    snapshot = torch.load(Path("private")/f"{i:02d}.pt",map_location="cpu",weights_only=True)
    assert snapshot["verified"] and snapshot["i"]==i
    task,text,leaves = load_task(expected)
    old = restore(task,text,leaves,snapshot["states"][0],0)
    history = mean_gradient(task,text,leaves)
    end = restore(task,text,leaves,snapshot["states"][1],1)
    local = mean_gradient(task,text,leaves)
    matrices = []
    for leaf,a,b in zip(leaves,old,end):
        d = b-a
        matrices.append((leaf, -d if text else a, d))
    assert len(matrices)==dict(language=16,transformer=49,cnn=20)[expected["setting"]]
    plans = []
    for j in range(cfg["repeats"]):
        # Same coordinate planes across methods and training seeds for each draw.
        gen = torch.Generator().manual_seed(cfg["plane_seed"]+j)
        plans.append([directions(d,dict(boundary=h,current=g),gen)
                      for (_,_,d),h,g in zip(matrices,history,local)])
    del history,local
    original = prior.evaluate(task,1,text)
    assert original==expected["frames"][-1]["scores"], "zero-rotation endpoint mismatch"
    trials = []
    for rep, signal, side, sign in product(range(len(plans)),cfg["signals"],cfg["sides"],(1,-1)):
        cert = apply(matrices,plans[rep],signal,side,sign*cfg["angles"][0],cfg["spectrum_tolerance"])
        scores = prior.evaluate(task,1,text)
        trials.append(dict(rep=rep,signal=signal,side=side,sign=sign,scores=scores,**cert))
    with torch.no_grad():
        for leaf,b in zip(leaves,end):
            if text:
                leaf.zero_()
            else:
                leaf.copy_(b.view_as(leaf))
    assert prior.evaluate(task,1,text)==original
    return dict(i=i,kind=expected["setting"],arm=expected["arm"],seed=expected["seed"],
                order=expected["order"],split="development",initial=expected["initial"],
                original=original,zero_verified=True,matrices=len(matrices),trials=trials,
                seconds=now()-t,peak_mib=torch.cuda.max_memory_allocated()/2**20)


if __name__=="__main__":
    setup()
    cfg=read("lock.json")
    lane=int(os.environ["LANE"])
    assert cfg["split"]=="development" and cfg["frozen"]
    assert all(Path("private/%02d.pt"%i).exists() for i in range(1,19))
    groups=[[8,7,3,4],[17,16,12,13],[5,1,9,2,6],[14,10,18,11,15]]
    assert sorted(sum(groups,[]))==list(range(1,19))
    for i in groups[lane]:
        path=Path("pair-%02d.json"%i)
        if path.exists():
            result=read(path)
            assert result["i"]==i and result["zero_verified"]
            continue
        check_space()
        torch.cuda.reset_peak_memory_stats()
        result=audit(i,cfg)
        record(path,result)
        print("complete",i,round(result["seconds"],2),flush=True)
        gc.collect()
        torch.cuda.empty_cache()
