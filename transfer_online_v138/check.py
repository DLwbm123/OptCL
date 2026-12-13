"""Verify that subsequent updates consume the corrected weights and keep moments."""
import torch
from torch.nn import functional as F
from engine import MatrixStep, capture
from replay import setup, read

setup()
torch.manual_seed(881)
cfg=read("lock.json")
for reject in (True,False):
    m=torch.nn.Linear(8,6,device="cuda",bias=False)
    orig=capture([m.weight])[0]
    ctrl=torch.nn.Linear(8,6,device="cuda",bias=False)
    ctrl.load_state_dict(m.state_dict())
    p=[m.weight]
    opt=torch.optim.Adam(p,lr=.01)
    plain=torch.optim.Adam(ctrl.parameters(),lr=.01)
    counter=[0]
    def guard():
        counter[0]+=1
        bad=reject and (counter[0]-1)%5!=0
        return dict(correct=int(not bad),n=1,ce=float(bad))
    runner=MatrixStep(opt,p,p,[orig],m,cfg,12,"online",guard,3)
    for j in range(12):
        x=torch.randn(20,8,device="cuda")
        y=torch.randint(3,6,(20,),device="cuda")
        for a,b in [(opt,m),(plain,ctrl)]:
            a.zero_grad()
            F.cross_entropy(b(x),y).backward()
        plain.step()
        runner.step(lambda:(m(x),y),lambda:None)
        if reject:
            assert torch.equal(m.weight,ctrl.weight)
        elif j==1:
            assert torch.equal(opt.state[m.weight]["exp_avg"],plain.state[ctrl.weight]["exp_avg"])
            assert not torch.equal(m.weight,ctrl.weight)
            sv=torch.linalg.svdvals
            assert torch.allclose(sv((m.weight-orig).double()),sv((ctrl.weight-orig).double()),atol=1e-6)
        elif j==2:
            assert not torch.equal(opt.state[m.weight]["exp_avg"],plain.state[ctrl.weight]["exp_avg"])
    assert all((d["angle"]==0)==reject for d in runner.log)
    assert m.training and len(runner.log)==6
print("passed")
