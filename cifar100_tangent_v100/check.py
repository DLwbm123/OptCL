"""End-to-end artificial panels. Exercise three blocks, gradients and the deployment copy."""
import sys
from pathlib import Path
import os
import warnings
import torch
from torch import nn
root=Path(__file__).resolve().parent.parent
os.environ.setdefault("BASE",str(root/"pacs_gate_v16"))
sys.path[:0]=[str(root),str(Path(__file__).resolve().parent)]
from update import Guided
from response_optimizer.frame import carry
from response_optimizer.readout import JointReadout


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,12,3,padding=1)
        self.bn1=nn.BatchNorm2d(12)
        self.relu=nn.ReLU()
        self.maxpool=nn.MaxPool2d(2)
        self.layer1=nn.Identity()
        self.layer2=nn.Sequential(nn.Conv2d(12,16,1),nn.SiLU())
        self.layer3=nn.Sequential(nn.Conv2d(16,16,1),nn.SiLU())
        self.layer4=nn.Sequential(nn.Conv2d(16,16,1),nn.SiLU())
        self.avgpool=nn.AdaptiveAvgPool2d((1,1))
        self.fc=nn.Linear(16,10)

    def forward(self,x):
        z=self.maxpool(self.relu(self.bn1(self.conv1(x))))
        z=self.layer4(self.layer3(self.layer2(self.layer1(z))))
        return self.fc(self.avgpool(z).flatten(1))


@torch.no_grad()
def run(mode):
    torch.manual_seed(12621)
    model=Net().eval()
    memo=[None]*3
    base=JointReadout(16,100,"cpu")
    for stage in range(3):
        if stage:
            old=model.fc
            model.fc=nn.Linear(16,10*(stage+1))
            model.fc.weight[:-10].copy_(old.weight)
            model.fc.bias[:-10].copy_(old.bias)
        images=torch.randn(100,3,16,16)
        labels=torch.arange(len(images))%10+stage*10
        batches=lambda:zip(images.split(20),labels.split(20))
        def panel():
            x=[]
            hook=model.fc.register_forward_pre_hook(lambda mod,z:x.append(z[0].bfloat16().float()))
            scores=torch.cat([model(v) for v,_ in batches()])
            hook.remove()
            return torch.cat(x),scores
        for p in model.parameters():
            p.grad=torch.ones_like(p)
        ctl=Guided(model,panel,batches,labels,memo,mode,base)
        ctl.n=13
        for _ in range(2):
            for p,_,_ in ctl.anchor:
                p.add_(torch.randn_like(p),alpha=.004)
            x,z=panel()
            slow,log=ctl.commit(x,z,lambda:panel()[0],ctl.proposal(x))
            assert torch.equal(panel()[0],slow)
            if stage:
                report=log["steering"]
                assert report["count"]>0 and report["norm"]<1.e-7
                assert report["leak"]<1.e-6
                if mode!="mirror":
                    assert report["identity"]<1.e-7
        if stage:
            assert torch.equal(model.fc.weight[:-10],old.weight)
            assert torch.equal(model.fc.bias[:-10],old.bias)
        assert all((p.grad==1).all() for p in model.parameters())
        saved=[p.clone() for p in model.parameters()]
        active=ctl.activate(log["s"],slow,lambda:panel()[0])
        assert torch.equal(panel()[0],active)
        ctl.settle()
        assert all(torch.equal(p,q) for p,q in zip(model.parameters(),saved))
        base=carry(base,ctl.x,slow,labels,True)[0] if stage else base
        base.observe(slow,labels,10*(stage+1))
        if mode=="open":
            assert all(p is None for p in memo)
        else:
            assert all(len(p)==stage+1 for p in memo)
    print(mode,report["predicted"],report["leak"],log["stored"])


torch.set_num_threads(1)
with warnings.catch_warnings():
    warnings.filterwarnings("ignore",message=".*CUDA is not available.*")
    for arm in ("tangent","open","ambient","mirror"):
        run(arm)
