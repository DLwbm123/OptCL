"""Shared runtime. No prior metrics or datasets loaded on import."""
from pathlib import Path
import os, sys, json, gc, time, shutil
import torch

root=Path.cwd().parent
base=root/"transfer_rotation_v135"
sys.path[:0]=[str(base),str(root)]
from replay import setup, read, now, record
from response_optimizer.cifar import strict
from rotate import pair_axis, apply

cfg=read("lock.json")
assert __debug__ and cfg["split"]=="development" and cfg["frozen"]
template=read(root/"transfer_pilot_v130/lock.json")
ids=sorted(sum(cfg["lanes"],[]))
assert ids==[i for i in range(1,19) if i not in (9,18)]


def spec(i):
    order,seed=cfg["pairs"][(i-1)//9]
    return dict(i=i,order=order,seed=seed,setting=cfg["settings"][(i-1)%3],
                arm=cfg["arms"][((i-1)//3)%3])


def space():
    used=sum(p.stat().st_size for p in Path(".").rglob("*") if p.is_file())
    assert used<1_500_000_000 and shutil.disk_usage(".").free>4_000_000_000


def save(path,obj):
    space()
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def matrices(task,text,leaves,snapshot):
    from audit import restore
    old=restore(task,text,leaves,snapshot["states"][0],0)
    end=restore(task,text,leaves,snapshot["states"][1],1)
    return [(p,a-b if text else a,b-a) for p,a,b in zip(leaves,old,end)],end


def planes(mats,seed):
    gen=torch.Generator().manual_seed(seed)
    return [[pair_axis(n,gen,d.device) for n in d.shape] for _,_,d in mats]


def axes_for(pairs,signs):
    split=signs.to("cuda").split([len(a) for pair in pairs for a,_,_ in pair])
    it=iter(split)
    return [[(a,b,{"s":next(it)}) for a,b,_ in pair] for pair in pairs]


@torch.no_grad()
def reset(mats,end,text):
    for (p,_,_),b in zip(mats,end):
        if text:
            p.zero_()
        else:
            p.copy_(b.view_as(p))


def invoke(fn,name):
    setup()
    lane=int(os.environ["LANE"])
    for i in cfg["lanes"][lane]:
        path=Path("private/%02d.pt"%i) if name=="select" else Path("results/pair-%02d.json"%i)
        if path.exists():
            r=load(path) if name=="select" else read(path)
            assert r["meta"]==spec(i) and r["done"]
            continue
        space()
        torch.cuda.reset_peak_memory_stats()
        start=now()
        with strict():
            result=fn(spec(i))
        result.update(meta=spec(i),done=True,seconds=now()-start,
                      mib=torch.cuda.max_memory_allocated()/2**20)
        if name=="select":
            save(path,result)
        else:
            record(path,result)
        print("complete",i,round(result["seconds"],2),flush=True)
        gc.collect()
        torch.cuda.empty_cache()
