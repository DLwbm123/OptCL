"""Development-only scoring in a separate process after every plan is frozen."""
from common import (base, cfg, ids, Path, load, invoke, planes, axes_for, apply, reset,
                    matrices, spec)
from audit import load_task, prior, reference
import torch


def judge(meta):
    i=meta["i"]
    plan=load(Path("private/%02d.pt"%i))
    assert plan["done"] and plan["meta"]==meta
    ref=reference(i)
    assert all(ref[k]==meta[k] for k in ("arm","setting","order","seed"))
    snap=load(base/"private"/f"{i:02d}.pt")
    task,text,leaves=load_task(meta)
    mats,end=matrices(task,text,leaves,snap)
    original=prior.evaluate(task,1,text)
    assert original==ref["frames"][-1]["scores"]
    scores=[]
    for seed,recipes in zip(cfg["planes"],plan["plans"]):
        pairs=planes(mats,seed)
        rnd=torch.cat([r for pair in pairs for _,_,r in pair])
        current={}
        def measure(signs,angle):
            if not angle:
                return dict(scores=original,angle=0)
            cert=apply(mats,axes_for(pairs,signs),"s","both",angle,cfg["tolerance"])
            return dict(scores=prior.evaluate(task,1,text),angle=angle,**cert)
        for name,row in recipes.items():
            s=row.pop("s")
            angle=row["angle"]
            current[name]=dict(**measure(s,angle),decision=row)
            if name in ("safe","plain"):
                raw=current[name] if angle==10 else measure(s,10)
                current[name+"_full"]={k:v for k,v in raw.items() if k!="decision"}
            if name=="safe":
                current["reverse"]=measure(-s,angle)
                current["plus"]=measure(rnd,angle)
                current["minus"]=measure(-rnd,angle)
        scores.append(current)
    reset(mats,end,text)
    assert prior.evaluate(task,1,text)==original
    return dict(original=original,initial=ref["initial"],guard=plan["original"],trials=scores,
                count=len(mats),selection_seconds=plan["seconds"],selection_mib=plan["mib"])


if __name__=="__main__":
    assert all(Path("private/%02d.pt"%i).exists() for i in ids)
    invoke(judge,"judge")
