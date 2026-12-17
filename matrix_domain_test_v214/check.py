"""Exercise the exact fixed-head adapter without images or test scores."""
import json
from types import SimpleNamespace
import torch
from torch import nn
from torchvision.models import resnet18
from trial import Fixed,validate,here


def test():
    torch.set_num_threads(1)
    torch.manual_seed(7800)
    plan=json.loads((here/"plan.json").read_text())
    validate(plan)
    model=resnet18(weights=None,num_classes=7)
    state=SimpleNamespace(rule="full",job=plan["jobs"][0],plan=plan,batches=2,bank=None)
    seen=[]
    for stage in range(2):
        opt=Fixed(model,None,state,stage,state.bank)
        for j in range(2):
            opt.zero_grad()
            z=model(torch.randn(2,3,224,224))
            nn.functional.cross_entropy(z,torch.tensor([j,4+j])).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        s=opt.finish()
        assert s["history"]==291536 and s["lr"]==[[0,.1]]
        assert s["checks"]["max_energy_excess"]<.01
        seen.append(dict(stage=stage+1,steps=opt.op.calls,carried=s["checks"]["carried"],bytes=s["history"]))
    return dict(shape=[2,3,224,224],stages=seen)


if __name__=="__main__":
    data=test()
    print(data)
    (here/"checks.json").write_text(json.dumps(data,indent=2)+"\n")
