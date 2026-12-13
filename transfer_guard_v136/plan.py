"""Direction selection reads only new-task panels and model resources."""
from types import SimpleNamespace
from torch.nn import functional as F
import torch
from common import (base, root, Path, load, template, cfg, invoke, matrices, planes,
                    apply, axes_for, reset)
from audit import add_effective_delta, restore
from response_optimizer.cifar import initialize
from transfer_pilot_v130.classification import Tiny
from transfer_study_v104.language import install, last_scores
from solve import slopes, signals


def construct(meta,text):
    if text:
        from transformers import AutoModelForCausalLM
        m=AutoModelForCausalLM.from_pretrained(root/"resources_v104",local_files_only=True,
            trust_remote_code=False,torch_dtype=torch.bfloat16,attn_implementation="sdpa",
            use_safetensors=True).cuda()
        h=template["language"]
        blocks=install(m,h["depth"],h["rank"],h["alpha"])
        leaves=[]
        for b in blocks:
            p=torch.zeros((len(b.b),b.a.shape[1]),device="cuda",requires_grad=True)
            add_effective_delta(b,p)
            leaves.append(p)
        return SimpleNamespace(model=m,blocks=blocks),leaves
    m=initialize(meta["seed"]) if meta["setting"]=="cnn" else Tiny().cuda()
    return SimpleNamespace(model=m,seed=meta["seed"]),[
        p for n,p in m.named_parameters() if not n.startswith("fc.") and p.ndim in (2,4)]


def logits(task,text,data,sl,check=False):
    x=data["x"][sl]
    if text:
        lengths=data["lengths"][sl]
        return last_scores(task.model,x[:,:int(lengths.max())],lengths)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=check):
        return task.model(x).float()


def gradients(task,text,leaves,snapshot,data,classes,protect=F.cross_entropy):
    restore(task,text,leaves,snapshot["states"][0],0)
    batch=2*classes
    blocks=[slice(j,j+batch) for j in range(0,cfg["design"]*classes,batch)]
    with torch.no_grad():
        targets=[logits(task,text,data,sl).softmax(-1) for sl in blocks]
    mats,end=matrices(task,text,leaves,snapshot)
    store=[[torch.zeros_like(x) for x in leaves] for _ in range(3)]
    cols=data["old_codes"] if text else torch.arange(10,device="cuda")
    for sl,target in zip(blocks,targets):
        z=logits(task,text,data,sl)
        logp=z.log_softmax(-1)
        objectives=(-(logp[:,:target.size(1)]*target).sum(-1).mean(),
                    protect(z,data["y"][sl]),-logp[:,cols].mean())
        for k,loss in enumerate(objectives):
            for g,v in zip(store[k],torch.autograd.grad(loss,leaves,retain_graph=k<2)):
                g.add_(v,alpha=1/len(blocks))
    return mats,end,[[g.reshape(len(g),-1) for g in group] for group in store]


@torch.no_grad()
def panel(task,text,data,classes):
    start=classes*cfg["design"]
    stride=60 if text else 120
    z=torch.cat([logits(task,text,data,slice(i,i+stride),True)
                 for i in range(start,len(data["y"]),stride)])
    y=data["y"][start:]
    assert torch.isfinite(z).all() and len(y)==classes*cfg["guard"]
    return dict(n=len(y),correct=int((z.argmax(-1)==y).sum()),ce=float(F.cross_entropy(z,y)))


def plan(meta,protect=F.cross_entropy,solver=signals):
    torch.manual_seed(meta["seed"])
    text=meta["setting"]=="language"
    classes=15 if text else 10
    prefix="y" if text else "x"
    data={k:v.cuda() for k,v in load(Path("private")/f"{prefix}{meta['order']}.pt").items()}
    assert len(data["y"])==classes*(cfg["design"]+cfg["guard"])
    assert all(len(set(g.tolist()))==classes for g in data["y"].split(classes))
    task,leaves=construct(meta,text)
    snapshot=load(base/"private"/("%02d.pt"%meta["i"]))
    assert snapshot["verified"] and snapshot["i"]==meta["i"]
    mats,end,grads=gradients(task,text,leaves,snapshot,data,classes,protect)
    original=panel(task,text,data,classes)
    plans=[]
    for seed in cfg["planes"]:
        pairs=planes(mats,seed)
        rand=torch.cat([r for pair in pairs for _,_,r in pair])
        recipes=solver(*(slopes(mats,pairs,g) for g in grads),rand)
        assert list(recipes)==cfg["signals"]
        for name,row in recipes.items():
            axes=axes_for(pairs,row["s"])
            row.update(angle=0,attempts=[])
            for angle in cfg["angles"][:-1]:
                cert=apply(mats,axes,"s","both",angle,cfg["tolerance"])
                q=panel(task,text,data,classes)
                ok=q["correct"]>=original["correct"] and q["ce"]<=original["ce"]+cfg["ce_slack"]
                row["attempts"].append(dict(angle=angle,ok=ok,**q,**cert))
                if ok:
                    row["angle"]=angle
                    break
        plans.append(recipes)
    reset(mats,end,text)
    assert panel(task,text,data,classes)==original
    return dict(plans=plans,original=original)


if __name__=="__main__":
    invoke(plan,"select")
