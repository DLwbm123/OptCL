"""Check identity of the reference, resource conservation, and unused-parameter behavior."""
import copy
import json
import os
import torch
from torch import nn
from trial import Trainer,source,here
from radii import Grouped,reserve
from batcher import Grouped as Reference
from matrix_domain_transfer_v208.trial import model as make_fixed


def compare(mode,transfer=False):
    torch.manual_seed(377)
    a=nn.Sequential(nn.Linear(4,8),nn.Tanh(),nn.Linear(8,8),nn.GELU(),nn.Linear(8,5)).double()
    b=copy.deepcopy(a)
    bank,previous={},{}
    error=0.
    for t in range(3):
        if t and transfer:
            a[-1]=nn.Linear(8,5).double()
            b[-1]=copy.deepcopy(a[-1])
        opt=Reference(list(a.parameters()),t,dict(rate=.1,target=.0002),"full",4,previous)
        o=Grouped(list(b.parameters()),t,dict(rate=.1,target=.0002),mode,4,bank)
        for j in range(4):
            for p,q in zip(a.parameters(),b.parameters(),strict=True):
                p.grad=torch.randn_like(p) if j else torch.zeros_like(p)
                q.grad=p.grad.clone()
            opt.step(.1)
            o.step(.1)
            error=max([error]+[float((p.detach()-q.detach()).abs().max()) for p,q in
                               zip(a.parameters(),b.parameters(),strict=True)])
        previous,_=opt.close()
        bank,s=o.close()
        assert s["max_energy_excess"]<1.e-7 and s["overspend"]<1.e-10
    assert error<1.e-10
    return error


def test(kind,mode):
    torch.manual_seed(239)
    net=make_fixed(kind,493101,"cpu")
    bank={}
    for stage in range(2):
        k=stage*10
        net.fc=nn.Linear(net.fc.in_features,k+10)
        old=net.fc.weight[:k].detach().clone()
        step=Trainer(net,stage,dict(rate=.1,target=.0002),mode,bank,k,36)
        for j in range(2):
            step.zero_grad()
            z=net(torch.randn(2,3,96,96))[:,k:]
            nn.functional.cross_entropy(z,torch.tensor([1,2])).backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            step.step()
        assert torch.equal(old,net.fc.weight[:k])
        bank,s=step.export()
        assert s["carried"]==(s["matrices"]-1 if stage else 0)
        assert s["rounding_units"]<1.01 and s["max_energy_excess"]<1.e-3
        assert s["overspend"]<1.e-9 and s["peak_multiplier"]<=2.
        if stage:
            assert (s["peak_multiplier"]>1.)==(mode in ("combined","reserve"))
    return dict(model=kind,mode=mode,matrices=s["matrices"],carried=s["carried"],bytes=s["state"],
                energy=s["max_energy_excess"],rounding=s["rounding_units"],boost=s["peak_multiplier"])


if __name__=="__main__":
    os.chdir(source)
    torch.set_num_threads(1)
    f=torch.tensor([1.,1.,1.,0.,0.],dtype=torch.float64)
    c=torch.tensor([0.,1.,20.,1.,0.],dtype=f.dtype)
    b=reserve(c,f)
    assert (b<=2.).all() and ((b.square()-1)*f<=c+1.e-12).all()
    assert (b-torch.tensor([1.,2**.5,2.,1.,1.],dtype=f.dtype)).abs().max()<1.e-12
    z=dict(identity=[compare("full"),compare("full",True),compare("reserve")],
           checks=[test(k,r) for k in ("cnn","transformer") for r in ("full","natural","reserve","combined")])
    (here/"checks.json").write_text(json.dumps(z,indent=2,allow_nan=False)+"\n")
    print(z["identity"],[r["boost"] for r in z["checks"]])
