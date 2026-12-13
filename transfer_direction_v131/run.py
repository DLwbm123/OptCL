"""One two-task fit per pair and setting. No validation calls inside the selector."""
from pathlib import Path
import gc
import json
import sys
import numpy as np
import torch
import transformers

here=Path.cwd()
root=here.parent
sys.path.insert(0,str(root))
from response_optimizer.cifar import now,record,strict
from transfer_pilot_v130.control import pack,write,unit,remember,intervene
from projection import construct,predict
from responses import panel,heldout,Vision,Text,Segment,Policy


def select(params,n,origin,full,hist,energy,loss,cfg):
    anchor=full.clone()
    anchor[:n]-=cfg["rollback"]*(full[:n]-origin[:n])
    write(params,anchor)
    @torch.no_grad()
    def read():
        return sum(float(loss(i)) for i in range(4))/4
    grad=torch.zeros_like(full)
    for i in range(4):
        grad.add_(pack(torch.autograd.grad(loss(i),params)),alpha=0.25)
    x,moves,certs,probes=construct(params,n,full,origin,hist,energy,grad,cfg)
    assert torch.equal(anchor,x)
    pts={"base":full,"rollback":anchor}
    choices={}
    initial=read()
    for k,v in moves.items():
        trials=[]
        for a in cfg["fractions"]:
            write(params,anchor+a*v)
            trials.append(read())
        assert trials[-1]==initial and np.isfinite(trials).all()
        alpha=cfg["fractions"][np.argmin(trials)]
        pts[k]=anchor+alpha*v
        choices[k]=dict(alpha=alpha,trials=trials,norm=float(v.norm()),
                        share_early=float(v[:n].square().sum()/v.square().sum().clamp_min(1e-30)))
    pts["no_check"]=anchor+moves["direction"]
    for key,v in probes.items():
        pts[key+"_plus"]=anchor+v
        pts[key+"_minus"]=anchor-v
    write(params,full)
    return pts,dict(choices=choices,certificates=certs,initial_loss=initial)


def pair(cfg,setting,seed,order,num):
    old=json.loads((root/"transfer_pilot_v130"/"lock.json").read_text())
    assert old["groups"]==cfg["groups"]==4
    old.update(order=order,seed=seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.reset_peak_memory_stats()
    start=now()
    if setting in ("cnn","transformer"):
        task=Vision(old,setting)
    elif setting=="language":
        task=Text(old)
    elif setting=="policy":
        task=Policy(old)
    else:
        assert setting=="segmentation"
        task=Segment(dict(old,order=cfg["mask_order"]))
    params=task.shared+task.comp
    n=sum(p.numel() for p in task.shared)
    count=old[setting if setting in old else "vision"]["steps"]
    steps1=task.train(0)
    assert steps1==count
    initial=task.evaluate()[0]
    origin=pack(params)
    with strict():
        energy=remember(params,task.observe,4)
        first=panel(task)
        hist=torch.stack([unit(pack(torch.autograd.grad(first(i),params))) for i in range(4)])
        del first
        assert hist.shape==energy.shape and bool((hist.norm(dim=1)>.99).all())
    assert torch.equal(origin,pack(params))
    print("stage",num,1,round(now()-start,2),flush=True)
    steps2=task.train(1)
    assert steps2==count
    full=pack(params)
    mark=now()
    with strict():
        points,proof=select(params,n,origin,full,hist,energy,panel(task),cfg)
        elapsed=now()-mark
        old_points,_=intervene(task.shared,task.comp,origin,energy,task.observe,old)
        points["prior_joint"]=old_points["joint"]
        points["prior_matched"]=old_points["matched"]
        del old_points
        assert torch.equal(full,pack(params))
        assert set(points)==set(cfg["arms"])|{p+s for p in cfg["probes"] for s in ("_plus","_minus")}
        predictions={k:predict(v,origin,hist,energy) for k,v in points.items()}
        # Measure the exact current training objective at the selected point.
        final=panel(task)
        write(params,points["direction"])
        value=sum(float(final(i).detach()) for i in range(4))/4
        assert value==min(proof["choices"]["direction"]["trials"])
        del final
    scores={}
    for k,v in points.items():
        write(params,v)
        scores[k]=heldout(task)
    write(params,full)
    assert [scores["base"]["old"],scores["base"]["new"]]==task.evaluate()
    return dict(setting=setting,order=order,seed=seed,split="development",
                initial=initial,steps=[steps1,steps2],seconds=now()-start,selection_seconds=elapsed,
                memory_per_method=hist.numel()*hist.element_size(),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                predictions=predictions,scores=scores,**proof)


if __name__=="__main__":
    cfg=json.loads(Path("lock.json").read_text())
    assert cfg["frozen"] and cfg["tasks"]==2 and cfg["split"]=="development"
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.mha.set_fastpath_enabled(False)
    record("environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,
                                  gpu=torch.cuda.get_device_properties(0).name,
                                  transformers=transformers.__version__))
    jobs=[(kind,order,seed) for order,seed in cfg["pairs"] for kind in cfg["settings"]]
    for num,(kind,order,seed) in enumerate(jobs,1):
        fname=f"pair-{num:02d}.json"
        if Path(fname).is_file():
            r=json.loads(Path(fname).read_text())
            assert (r["setting"],r["order"],r["seed"])==(kind,order,seed)
            continue
        result=pair(cfg,kind,seed,order,num)
        record(fname,result)
        print("stage",num,2,round(result["seconds"],2),flush=True)
        gc.collect()
        torch.cuda.empty_cache()
