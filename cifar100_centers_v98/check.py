"""Integration on two artificial tasks, without CIFAR files or downloaded weights."""
import sys
from pathlib import Path
import os
import warnings
import torch
from torchvision.models import resnet18

root=Path(__file__).resolve().parent.parent
os.environ.setdefault("BASE",str(root/"pacs_gate_v16"))
sys.path[:0]=[str(root),str(Path(__file__).resolve().parent)]
from update import Anchored,DualStep
from centers import MARGIN


torch.set_num_threads(1)
torch.manual_seed(3777)
images=torch.randn(40,3,32,32)
labels=torch.arange(len(images))%10
def batches():
    return zip(images.split(10),labels.split(10))


def panel():
    pool=[]
    hook=model.fc.register_forward_pre_hook(lambda m,x:pool.append(x[0].bfloat16().float()))
    logits=torch.cat([model(x) for x,_ in batches()])
    hook.remove()
    return torch.cat(pool),logits


@torch.no_grad()
def check(mode):
    old={}
    for g in range(2):
        if g:
            # Do not assign ten different labels to the same forty inputs.
            images.normal_()
            prev=model.fc
            model.fc=torch.nn.Linear(512,20)
            model.fc.weight[:10].copy_(prev.weight)
            model.fc.bias[:10].copy_(prev.bias)
        ctl=Anchored(model,panel,batches,labels,old,mode)
        ctl.n=13
        for _ in range(2):
            for p,_,_ in ctl.anchor:
                p.add_(torch.randn_like(p),alpha=2.e-4)
            x,z=panel()
            pts=ctl.proposal(x)
            slow,log=ctl.commit(x,z,lambda:panel()[0],pts)
            assert torch.equal(panel()[0],slow)
        saved=[p.clone() for p in model.parameters()]
        assert (log["s"]>0)==bool(g)
        live=ctl.activate(log["s"],slow,lambda:panel()[0])
        assert torch.equal(live,panel()[0])
        if mode!="dual":
            assert torch.equal(ctl.exposed["w"].T,model.fc.weight)
            assert torch.equal(ctl.exposed["b"],model.fc.bias)
        for name in ("rows","live"):
            if mode!="bare":
                assert log[name]["margin"]>MARGIN-1.e-4,(mode,g,name,log[name]["margin"])
                assert log[name]["min_radius"]>0.
        ctl.settle()
        assert all(torch.equal(p,v) for p,v in zip(model.parameters(),saved))
        if g:
            assert torch.equal(prev.weight,model.fc.weight[:10])
            assert torch.equal(prev.bias,model.fc.bias[:10])
        if mode!="dual":
            assert torch.equal(old["w"].T,model.fc.weight)
            assert torch.equal(old["b"],model.fc.bias)
        assert len(old["mean"])==10*(g+1)
    print(mode,log["rows"]["margin"],log["live"]["margin"])


with warnings.catch_warnings():
    warnings.filterwarnings("ignore",message=".*CUDA is not available.*")
    for arm in ("anchored","bare","silent","fixed","dual"):
        model=resnet18(weights=None,num_classes=10).eval()
        check(arm)
