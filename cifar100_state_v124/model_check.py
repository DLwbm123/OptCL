"""Check state writes, matched first proposals and recovery on a full three-block model."""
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


def trial(arm,groups):
    torch.manual_seed(270996)
    model=Model()
    model.fc=nn.Linear(11,groups*10)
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
    wrap=run.Wrap(update)
    if arm in ("dual","offline"):
        ctrl=(run.DualStep(model,panel,None) if arm=="dual" else
              run.Matched(model,panel,None,groups-1,"offline"))
    else:
        ctrl=wrap.make(None,model,panel,None,None,arm)
        update=wrap.epoch
    entries=[]
    orig=ctrl.origin
    for i in range(15):
        update(model,opt)
        f,z=panel()
        points=[ctrl.x.float(),features(orig,orig,model),features(orig,model,model),f]
        slow,log=ctrl.commit(f,z,lambda:panel()[0],points)
        state=log.pop("state",[])
        assert bool(state)==(arm not in ("dual","offline") and groups>1 and i<14)
        if state:
            assert len(state)==3 and all(r["step"]==3*(i+1) and r["write_error"]<1.e-5 for r in state)
        entries.append(log)
    ctrl.activate(log["s"],slow,lambda:panel()[0])
    live=deepcopy(model.state_dict())
    ctrl.settle()
    return entries,[*live.values(),*model.state_dict().values(),*(s[k] for s in opt.state.values()
                                                         for k in ("exp_avg","exp_avg_sq"))]



if __name__=="__main__":
    torch.set_num_threads(1)
    for groups in (1,2):
        for base,variants in (("dual",["project","select","scale","reset","distance"]),("offline",["profiled"])):
            ref,tensors=trial(base,groups)
            for variant in variants:
                rows,output=trial(variant,groups)
                assert rows[0]==ref[0]
                assert all(torch.isfinite(z).all() for z in output)
                identical=all(torch.equal(x,y) for x,y in zip(tensors,output))
                if groups==1:
                    assert identical and rows==ref
                else:
                    assert not identical
    print("checked first and next task for all six state changes")
