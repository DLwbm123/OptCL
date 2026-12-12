"""Separate temporary training parameters from a projected deployment model."""
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import json
from statistics import mean
from types import SimpleNamespace

OUT = Path.cwd()
root = OUT.parent
sys.path[:0] = [str(root),str(root/"pacs_response_v50"),str(Path(__file__).resolve().parent)]
from allocation import Allocation
from pacs_response_v50.run import (v,DomainStep,capture,model_init,record,now,
                                   numerical_bytes,ORDERS)


def trajectory(data,stage,seed,oi,mult,arm,allocator=None):
    assert stage in ("cal","confirm")
    if allocator is None:
        assert arm in ("shadow","scalar","feedback")
        allocator=Allocation(arm=="scalar")
    else:
        assert arm not in ("shadow","scalar","feedback")
    fname=f"{arm}-{stage}-{seed}-{oi}-{mult}.json"
    if (OUT/fname).is_file():
        return json.loads((OUT/fname).read_text())
    model=model_init(seed)
    cfg=SimpleNamespace(model="RESNET18_PACS",optimizer="adam",lr=mult*5.e-5)
    seen,curve,logs=[],[],[]
    elapsed,peak,state=0.,0,0
    history=None
    for j,domain in enumerate(ORDERS[oi]):
        torch.cuda.reset_peak_memory_stats()
        train=data.load(domain,("train",))
        seen.append(data.load(domain,("cal",) if stage=="cal" else ("decision",)))
        t=now()
        opt=v.get_optimizer(model,cfg,saved_codebooks=None,task_id=j)
        ctl=DomainStep(model,data,train,history) if j else None
        elapsed+=now()-t
        for ep in range(15):
            t=now()
            model.train()
            for layer in model.modules():
                if isinstance(layer,nn.modules.batchnorm._BatchNorm):
                    layer.eval()
            steps=0
            for x,y in data.batches(train,seed*10000+j*100+ep):
                opt.zero_grad()
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss=F.cross_entropy(model(x),y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                steps+=1
            assert steps==(len(train[1])+31)//32
            previous=None
            if j:
                if arm!="feedback" and (ep<14 or hasattr(allocator,"deploy")):
                    previous=[p.detach().clone() for p in model.parameters()]
                if hasattr(allocator,"deploy"):
                    log=allocator.deploy(ctl,previous)
                else:
                    _,log=ctl.commit(allocator=allocator)
                logs.append(log)
            elapsed+=now()-t
            values=[v.acc(model,data,t) for t in seen]
            curve.append(dict(domain=j,epoch=ep+1,acc=values,steps=steps))
            state=max(state,numerical_bytes([opt,history,previous,
                        {k:value for k,value in vars(ctl).items() if k not in ("data","pair","model")} if j else None],model))
            if previous is not None and ep<14:
                t=now()
                with torch.no_grad():
                    for p,w in zip(model.parameters(),previous):
                        p.copy_(w)
                    del p,w
                elapsed+=now()-t
            del previous
        if not j:
            t=now()
            feat,_=capture(model,data,train)
            history=feat.T@feat/len(feat)
            del feat
            elapsed+=now()-t
        peak=max(peak,torch.cuda.max_memory_allocated())
        print("progress",stage,seed,oi,mult,j+1,round(elapsed,2),flush=True)
        del opt,train,ctl
    old,new=curve[-1]["acc"]
    stats = dict(stage=stage,seed=seed,order=ORDERS[oi],mult=mult,arm=arm,cl="none",
                 ap=(old+new)/2,af=max(v["acc"][0] for v in curve)-old,
                 old=curve[14]["acc"][0],new=new,auc=mean(v["acc"][1] for v in curve[15:]),
                 train_s=elapsed,state_bytes=state,peak_bytes=peak,curve=curve,checks=logs)
    record(fname,stats)
    return stats


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    data=v.Images()
    for arm in ("shadow","scalar","feedback"):
        candidates={}
        for mult in (1.,.5,2.):
            rows=[trajectory(data,"cal",316010,i,mult,arm) for i in range(2)]
            candidates[mult]={k:mean(r[k] for r in rows) for k in ("ap","af","old","new","auc")}
        choice=min(candidates,key=lambda m:(-candidates[m]["ap"],candidates[m]["af"]))
        record(arm+"-selection.json",dict(selected=choice,calibration=candidates))
