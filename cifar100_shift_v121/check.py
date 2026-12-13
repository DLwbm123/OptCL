"""End-to-end artificial panels. Exercise three blocks, gradients and the deployment copy."""
import sys
from pathlib import Path
import os
import warnings
import torch
from torch import nn
root=Path(__file__).resolve().parent.parent
os.environ.setdefault("BASE",str(root/"pacs_gate_v16"))
sys.path[:0]=[str(root),str(Path(__file__).resolve().parent),str(root/"cifar100_deploy_v112")]
from steering import Steering as Paired
from shifted import Moving
from torch.nn import functional as F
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
        return self.fc(self.avgpool(z).flatten(1).bfloat16().float())


@torch.no_grad()
def run(mode):
    torch.manual_seed(12621)
    model=Net().eval()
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
            hook=model.fc.register_forward_pre_hook(lambda mod,z:x.append(z[0]))
            scores=torch.cat([model(v) for v,_ in batches()])
            hook.remove()
            return torch.cat(x),scores
        for p in model.parameters():
            p.grad=torch.ones_like(p)
        ctl=Paired(model,panel,batches)
        ctl.labels=labels
        ctl.mode=mode
        ctl.base=base
        ctl.n=13
        for _ in range(2):
            for p,_,_ in ctl.anchor:
                p.add_(torch.randn_like(p),alpha=.004)
            x,z=panel()
            slow,log=ctl.commit(x,z,lambda:panel()[0],ctl.proposal(x))
            assert torch.equal(panel()[0],slow)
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
        if stage:
            r=log["deploy"]
            assert r["vjp_mismatch"]==0
            for z in r["tries"]:
                assert z["radius"]<1.e-9 and z["rounding"]<.001
                if mode!="equal":
                    assert abs(z["gap"])<1.e-9 and min(z["old"],z["current"])>=-1.e-10
            if mode!="mirror":
                assert all(a<=b for a,b in zip(r["after"],r["before"]))
        assert all((p.grad==1).all() for p in model.parameters())
    print(mode,r["accepted"],r["tries"][0]["gap"])


def analytic():
    torch.manual_seed(36479)
    exact=graderr=shift_err=0.
    for seed in range(60):
        k=10*(1+seed%3)
        d=7+seed%6
        n=40+10*(seed%5)
        old=JointReadout(d,100,"cpu")
        so=torch.randn(7*k,d,dtype=torch.float64)
        oy=torch.arange(7*k)%k
        old.observe(so,oy,k)
        start=torch.randn(n,d,dtype=torch.float64)
        labels=k+torch.arange(n)%10
        panel=(start+torch.randn_like(start)*.45)
        z=F.normalize(panel,dim=1).requires_grad_()
        rule=Moving(old,start,labels)
        values,(q,w,rho,lev)=rule.terms(z,detail=True)
        baseline=Moving(old,start,labels,"plain").terms(z)
        fixed=Moving(old,start,labels,"stopped").terms(z)
        assert torch.equal(baseline[1],values[1]) and torch.equal(fixed,values)
        mean=(z@q.T-F.normalize(start,dim=1)).mean(0)
        predicted=(F.normalize(so,dim=1)+mean)@w[:-1]+w[-1]
        target=F.one_hot(oy,k+10).double()
        cost=(predicted-target).square().sum()/len(target)
        exact=max(exact,abs(float((cost-values[0]).detach())))
        analytic=torch.autograd.grad(values[0],z,retain_graph=True)[0]
        direct=torch.autograd.grad(cost,z,retain_graph=True)[0]
        shift_err=max(shift_err,float((analytic-direct).abs().max()))
        p=F.normalize(torch.randn_like(z),dim=0)/d**.5
        step=1.e-5
        a=rule.terms(z.detach()+step*p)[0]
        b=rule.terms(z.detach()-step*p)[0]
        graderr=max(graderr,float(((a-b)/(2*step)-(analytic*p).sum()).abs()))
        common_gradient=torch.autograd.grad(values[0]-fixed[0],z)[0]
        assert common_gradient.norm()>1.e-7
    print("explicit loss, explicit gradient, symmetric difference",exact,shift_err,graderr)
    assert exact<1.e-10 and shift_err<1.e-10 and graderr<1.e-7


torch.set_num_threads(1)
analytic()
with warnings.catch_warnings():
    warnings.filterwarnings("ignore",message=".*CUDA is not available.*")
    for arm in ("move","plain","stopped","equal","mirror"):
        run(arm)
