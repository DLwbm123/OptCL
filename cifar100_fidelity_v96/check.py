"""CPU-only integration check with artificial inputs. Does not use data or weights."""
import sys
from pathlib import Path
import os
import warnings
import torch
from torchvision.models import resnet18

root=Path(__file__).resolve().parent.parent
os.environ.setdefault("BASE",str(root/"pacs_gate_v16"))
sys.path[:0]=[str(root),str(Path(__file__).resolve().parent)]
from refine import Refined,collect

torch.set_num_threads(1)
torch.manual_seed(773)
images=torch.randn(30,3,32,32)
labels=torch.arange(30)%10
model=resnet18(weights=None,num_classes=20).eval()
def batches():
    return [(x,y) for x,y in zip(images.split(10),labels.split(10))]


@torch.no_grad()
def panel():
    pool=[]
    hook=model.fc.register_forward_pre_hook(lambda m,x:pool.append(x[0].bfloat16().float()))
    logits=torch.cat([model(x) for x,_ in batches()])
    hook.remove()
    return torch.cat(pool),logits


@torch.no_grad()
def smoke():
    past=[torch.randn(z.size(0),10,dtype=z.dtype) for z in collect(model,batches,labels).values()]
    old=model.fc.weight[:10].clone()
    ctl=Refined(model,panel,batches,labels+10,past,"fidelity")
    ctl.n=13
    for j in range(2):
        for p,_,_ in ctl.anchor:
            p.add_(torch.randn_like(p),alpha=3.e-4)
        candidate,z=panel()
        points=ctl.proposal(candidate)
        slow,log=ctl.commit(candidate,z,lambda:panel()[0],points)
        assert log["reallocation"]["count"]>0 and torch.equal(panel()[0],slow)
    assert all(x.size(1)==20 for x in past)
    saved=[p.clone() for p in model.parameters()]
    assert 0.<log["s"]<=1.
    live=ctl.activate(log["s"],slow,lambda:panel()[0])
    assert log["deployed"]["count"]>0
    assert torch.equal(panel()[0],live)
    assert torch.equal(model.fc.weight[:10],old)
    ctl.settle()
    assert all(torch.equal(p,v) for p,v in zip(model.parameters(),saved))
    for k in ("reallocation","deployed"):
        r=log[k]
        print(k,r["count"],r["gap"],r["final"]/r["initial"],r["action_sq"]/r["radius_sq"])


with warnings.catch_warnings():
    warnings.filterwarnings("ignore",message=".*CUDA is not available.*")
    smoke()
