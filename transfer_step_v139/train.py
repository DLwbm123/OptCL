"""Second-task per-step optimizer on fresh, fully paired development streams."""
import sys,runpy,gc,os,shutil
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from turn import Proposal

root=Path.cwd().parent
sys.path.insert(0,str(root/"transfer_online_v138"))
shared=runpy.run_path(str(root/"transfer_online_v138/train.py"))
from engine import capture,put,now
from replay import setup,prior,read,record


def loop(arm,task,text,fit,params,writable,anchor,meta,h,cfg):
    seed=meta["seed"]
    torch.manual_seed(seed+100)
    put(writable,anchor)
    model=task.model
    if text:
        model.eval()
    else:
        model.train()
        for m in model.modules():
            if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):
                m.eval()
    opt=shared["start"](task,text,h)
    steps=cfg["steps"]["language" if text else "vision"]
    engine=Proposal(params,cfg["angle"],arm,seed)
    audit=[]
    torch.cuda.reset_peak_memory_stats()
    elapsed=now()
    for i,(x,y) in enumerate(shared["stream"](task,text,fit,seed,h["epochs"]),1):
        opt.zero_grad(set_to_none=True)
        def scores():
            if text:
                return task.scores(x)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                return model(x),y
        def objective(z,y):
            return F.cross_entropy(z.float(),y) if text else F.cross_entropy(z[:,10:].float(),y-10)
        proxy=None
        if arm in ("step","free","joint"):
            with torch.no_grad():
                live=capture(writable)
                try:
                    put(writable,anchor)
                    z,_=scores()
                    teacher=(z if text else z[:,:10]).float().softmax(-1)
                finally:
                    put(writable,live)
                    del live
        z,target=scores()
        loss=objective(z,target)
        extra=None
        if arm=="joint":
            assert not text
            extra=torch.autograd.grad(F.cross_entropy(z.float(),target),params,retain_graph=True)
        if arm in ("step","free","joint"):
            transfer=-(z.float().log_softmax(-1)[:,:teacher.size(1)]*teacher).sum(-1).mean()
            proxy=torch.autograd.grad(transfer,params,retain_graph=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(writable,1.,error_if_nonfinite=True)
        if arm!="base":
            start=capture(params)
        opt.step()
        if arm!="base":
            sample=i in (1,round(steps/2),steps)
            with torch.no_grad():
                check_full="joint" in cfg["variants"]
                if sample:
                    zz,yy=scores()
                    pre=objective(zz,yy)
                    if check_full:
                        pre_full=F.cross_entropy(zz.float(),yy)
                engine.apply(start,proxy,i,extra)
                if sample:
                    zz,yy=scores()
                    post=objective(zz,yy)
                    item=dict(index=i,pre=float(pre),post=float(post),
                              linear=float(engine.metrics[-1][0]*engine.metrics[-1][-1]))
                    if check_full:
                        item.update(pre_full=float(pre_full),post_full=float(F.cross_entropy(zz.float(),yy)))
                    audit.append(item)
            del start,proxy,extra
    seconds=now()-elapsed
    assert i==steps and all(int(opt.state[p]["step"])==steps for p in params)
    if not text:
        for p,v in zip(writable,anchor):
            if p is model.fc.weight or p is model.fc.bias:
                assert torch.equal(p[:10],v[:10])
    else:
        assert all(b.a.shape[0]==b.b.shape[1]==8 for b in task.blocks)
    model.eval()
    metrics=None if arm=="base" else engine.finish()
    return dict(scores=prior.evaluate(task,1,text),metrics=metrics,steps=steps,audit=audit,
                seconds=seconds,mib=torch.cuda.max_memory_allocated()/2**20)


def run(i,cfg):
    group,j=divmod(i-1,len(cfg["settings"]))
    kind=cfg["settings"][j]
    order,seed=cfg["pairs"][group]
    text=kind=="language"
    config=read(root/"transfer_pilot_v130/lock.json")
    config.update(order=order,seed=seed)
    h=config["language" if text else "vision"]
    meta=dict(i=i,kind=kind,order=order,seed=seed,split="development")
    torch.manual_seed(seed)
    np.random.seed(seed)
    task=prior.Text(config).task if text else prior.Vision(config,kind)
    fit,_,_=shared["split"](task,text,cfg)
    initial=shared["train_first"](task,text,meta,h)
    print("ready",i,flush=True)
    writable=[p for p in task.model.parameters() if p.requires_grad]
    params=[p for n,p in task.model.named_parameters() if p.requires_grad and
            p.ndim in (2,4) and not n.startswith("fc.")]
    assert len(params)==dict(language=32,cnn=20,transformer=49)[kind]
    anchor=capture(writable)
    branches={}
    for arm in cfg["variants"]:
        b=loop(arm,task,text,fit,params,writable,anchor,meta,h,cfg)
        branches[arm]=b
        print("stage",i,len(branches),round(b["seconds"],2),flush=True)
    return dict(**meta,initial=initial,branches=branches,fit=len(fit))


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
            assert r["i"]==i and set(r["branches"])==set(cfg["variants"])
            continue
        assert shutil.disk_usage(".").free>4_000_000_000
        assert sum(p.stat().st_size for p in Path(".").rglob("*") if p.is_file())<1_500_000_000
        record(path,run(i,cfg))
        print("complete",i,flush=True)
        gc.collect()
        torch.cuda.empty_cache()
