"""Compare 15 commits on a small CPU model with and without the observer."""
from copy import deepcopy
import torch
from torch import nn
import run


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Linear(8,15)
        self.layer3=nn.Linear(15,12)
        self.layer4=nn.Linear(12,11)
        self.fc=nn.Linear(11,20)


def trial(tracing):
    torch.manual_seed(270996)
    model=Model()
    x=torch.randn(90,8)
    y=torch.randint(10,(90,))
    def features(a,b,c):
        f=c.layer4(b.layer3(a.conv1(x).tanh()).tanh())
        return f.bfloat16().float()
    def panel():
        f=features(model,model,model)
        return f,model.fc(f)
    def update(m,opt):
        for _ in range(3):
            opt.zero_grad()
            nn.functional.cross_entropy(panel()[1][:,-10:],y).backward()
            opt.step()
    opt=torch.optim.Adam(model.parameters(),lr=2.5e-5)
    if tracing:
        wrap=run.Attach(update)
        ctrl=wrap.make(None,model,panel,None,None,"dual")
        update=wrap.epoch
    else:
        ctrl=run.DualStep(model,panel,None)
    orig=ctrl.origin
    for i in range(15):
        update(model,opt)
        f,z=panel()
        points=[ctrl.x.float(),features(orig,orig,model),features(orig,model,model),f]
        slow,log=ctrl.commit(f,z,lambda:panel()[0],points)
        if tracing and i:
            assert all(k["horizon"]==3 and k["error"]<1.e-5 for k in log["carry"])
    ctrl.activate(log["s"],slow,lambda:panel()[0])
    live=deepcopy(model.state_dict())
    ctrl.settle()
    return [*live.values(),*model.state_dict().values(),*(s[k] for s in opt.state.values()
                                                         for k in ("exp_avg","exp_avg_sq"))]


if __name__=="__main__":
    torch.set_num_threads(1)
    a,b=trial(False),trial(True)
    assert len(a)==len(b) and all(torch.equal(x,y) for x,y in zip(a,b))
    print("matched parameters and optimizer tensors",len(a))
