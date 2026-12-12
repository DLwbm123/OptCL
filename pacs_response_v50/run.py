"""PACS calibration of an optimizer for a shared seven-row classifier."""
from pathlib import Path
import json
import os
import random
import sys
from statistics import mean
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.cifar import OUT, BASE, now, record
from response_optimizer.engine import numerical_bytes
from domain import DomainStep, capture

sys.path.insert(0,str(BASE))
os.chdir(BASE)
if (BASE/"worker.py").is_file():
    import worker as v
else:
    import job as v


ORDERS = [("photo","sketch"),("sketch","photo")]


def model_init(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.hub.set_dir(str(BASE/"cache/hub"))
    model = v.get_resnet18_PACS(pretrained=True).cuda()
    init = torch.load(BASE/"cache/hub/checkpoints/resnet18-f37072fd.pth",map_location="cpu",weights_only=True)
    for k,b in model.backbone.named_buffers():
        if k in init:
            b.copy_(init[k])
    assert model.head.fc[0].out_features==7
    return model


def trajectory(data,stage,seed,oi,mult,anchor="task",allocator=None):
    if allocator is None:
        assert anchor in ("task","local","body","carry","project")
    else:
        assert anchor not in ("task","local","body","carry","project")
    name = ("" if anchor=="task" else anchor+"-")+f"{stage}-{seed}-{oi}-{mult}.json"
    if (OUT/name).exists():
        return json.loads((OUT/name).read_text())
    order = ORDERS[oi]
    history = None
    model = model_init(seed)
    test,curve,checks = [],[],[]
    elapsed,peak,state = 0.,0,0
    cfg = SimpleNamespace(model="RESNET18_PACS",optimizer="adam",lr=mult*5.e-5)
    for j,domain in enumerate(order):
        torch.cuda.reset_peak_memory_stats()
        train = data.load(domain,("train",))
        test.append(data.load(domain,("cal",) if stage in ("smoke","cal") else ("decision",)))
        t0 = now()
        opt = v.get_optimizer(model,cfg,saved_codebooks=None,task_id=j)
        ctl = DomainStep(model,data,train,history) if j else None
        debt = None
        elapsed += now()-t0
        for ep in range(1 if stage=="smoke" else 15):
            t0 = now()
            if j and ep and anchor!="task":
                previous = ctl.w0
                del ctl
                ctl = DomainStep(model,data,train,history)
                if anchor=="body":
                    ctl.w0 = previous
                del previous
            model.train()
            for layer in model.modules():
                if isinstance(layer,nn.modules.batchnorm._BatchNorm):
                    layer.eval()
            steps = 0
            for x,y in data.batches(train,seed*10000+j*100+ep):
                opt.zero_grad()
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(x),y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                steps += 1
                if stage=="smoke" and steps>=40:
                    break
            if stage!="smoke":
                assert steps==(len(train[1])+31)//32
            if ctl is not None:
                if anchor in ("carry","project"):
                    from feedback import correct
                    features,log,debt = correct(ctl,debt,anchor)
                elif allocator is not None:
                    features,log = ctl.commit(allocator=allocator)
                else:
                    features,log = ctl.commit()
                checks.append(log)
            elapsed += now()-t0
            state = max(state,numerical_bytes([opt,history,debt,vars(allocator) if hasattr(allocator,"prepare") else None,
                        {k:val for k,val in vars(ctl).items() if k not in ("data","pair","model")} if ctl else None],model))
            row = [v.acc(model,data,p) for p in test]
            curve.append(dict(domain=j,epoch=ep+1,acc=row,steps=steps))
        if j+1<len(order):
            t0 = now()
            if ctl is None:
                features,_ = capture(model,data,train)
            moment = features.T@features/len(features)
            history = moment if history is None else (history*j+moment)/(j+1)
            elapsed += now()-t0
            state = max(state,numerical_bytes([opt,history],model))
        peak = max(peak,torch.cuda.max_memory_allocated())
        del opt,ctl,train,features
        print("progress",stage,seed,oi,mult,j+1,round(elapsed,2),flush=True)
    final = curve[-1]["acc"]
    ap = mean(final)
    af = max(r["acc"][0] for r in curve)-final[0]
    old = [r["acc"][0] for r in curve if r["domain"]==0][-1]
    auc = mean(r["acc"][1] for r in curve if r["domain"]==1)
    result = dict(stage=stage,seed=seed,order=order,mult=mult,arm="response",cl="none",
                  ap=ap,af=af,old=old,new=final[1],auc=auc,train_s=elapsed,state_bytes=state,
                  peak_bytes=peak,curve=curve,checks=checks)
    if anchor!="task":
        result.update(arm=anchor)
    record(name,result)
    return result


def calibrate():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    data = v.Images()
    smoke = trajectory(data,"smoke",316000,0,1.)
    assert len(smoke["checks"])==1 and smoke["checks"][0]["kkt"]<1.e-6
    candidates = {}
    for mult in (1.,.5,2.):
        rows = [trajectory(data,"cal",316010,i,mult) for i in range(2)]
        candidates[mult] = {k:mean(r[k] for r in rows) for k in ("ap","af","old","new","auc")}
    selected = min(candidates,key=lambda m:(-candidates[m]["ap"],candidates[m]["af"]))
    record("selection.json",dict(selected=selected,calibration=candidates))


if __name__=="__main__":
    calibrate()
