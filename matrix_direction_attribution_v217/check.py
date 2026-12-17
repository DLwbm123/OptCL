"""Pairwise update checks, including identity against the prior batched kernel."""
import copy
import json
from pathlib import Path
import torch
from torch import nn
from controlled import Grouped
from matching import Original


def simulate(mode):
    torch.manual_seed(837)
    net=nn.Sequential(nn.Linear(8,17),nn.Tanh(),nn.Linear(17,17),nn.SiLU(),nn.Linear(17,5)).double()
    other=copy.deepcopy(net)
    plan=dict(rate=.1,target=.0002,max_gain=50)
    bank,reference={},{}
    biggest=0.
    for stage in range(3):
        if stage:
            net[-1]=nn.Linear(17,5).double()
            other[-1]=copy.deepcopy(net[-1])
        op=Grouped(list(net.parameters()),stage,plan,mode,3,bank)
        existing=Original(list(other.parameters()),stage,plan,"restore",3,reference)
        for _ in range(3):
            for p,q in zip(net.parameters(),other.parameters(),strict=True):
                p.grad=torch.randn_like(p)
                q.grad=p.grad.clone()
            op.step(.1)
            existing.step(.1)
            err=max(float((p.detach()-q.detach()).abs().max()) for p,q in
                    zip(net.parameters(),other.parameters(),strict=True))
            biggest=max(err,biggest)
            if mode=="restore" or not stage:
                assert err<1.e-12
        bank,z=op.close()
        reference,_=existing.close()
        assert z["carried"]==(2 if stage else 0)
        if mode!="length":
            assert z["work_match"]<1.e-10
        if mode!="work":
            assert z["length_match"]<1.e-10
        if mode=="age":
            assert [float(bank[id(p)][1].item()) for p in net.parameters() if p.ndim==2]==[stage+1,stage+1,1]
    assert (biggest>1.e-8)==(mode!="restore")
    return dict(mode=mode,max_diff=biggest,work=z["work_match"],length=z["length_match"])


if __name__=="__main__":
    torch.set_num_threads(1)
    data=[simulate(mode) for mode in ("restore","age","work","length")]
    print(data)
    Path("checks.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
