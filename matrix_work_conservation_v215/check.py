"""History duplication, work identity, and a three-task integration check."""
import json
from pathlib import Path
import torch
from torch import nn
from normed import Grouped,normalize,multiplier
from matrix_signed_metric_v209.optimizer import observe,unpack


def test():
    torch.set_num_threads(1)
    torch.manual_seed(93152)
    dtype=torch.float64
    x=torch.randn(8,5,9,dtype=dtype)
    a,b,l,r=observe(x)
    single=torch.cat((a,b,l,r),-1)
    repeated=torch.cat((7*a,7*b,7**.5*l,7**.5*r),-1)
    diff=float((normalize(repeated,5,9)-single).abs().max())
    assert diff<1.e-12
    p=torch.rand(11,37,dtype=dtype)+.01
    w=torch.rand_like(p)+.01
    k=multiplier(w.sum(-1),p.sum(-1))
    assert torch.allclose((k[:,None]*p).sum(1),w.sum(1))
    # Every perturbation in the constraint kernel increases the diagonal objective.
    u=torch.randn_like(p)
    u=u-(u*p).sum(-1,keepdim=True)/p.sum(-1,keepdim=True)
    lhs=(p*(k[:,None]+u-1).square()).sum(1)
    rhs=(p*(k[:,None]-1).square()).sum(1)
    assert torch.all(lhs>rhs)
    summary=[]
    for name in ("natural","average","restore","average_restore"):
        net=nn.Sequential(nn.Linear(7,9),nn.Tanh(),nn.Linear(9,9),nn.SiLU(),nn.Linear(9,4)).double()
        book={}
        cfg=dict(rate=.1,target=.0002,max_gain=50)
        for t in range(3):
            net[-1]=nn.Linear(9,4).double()
            op=Grouped(list(net.parameters()),t,cfg,name,4,book)
            before=[p.detach().clone() for p in net.parameters()]
            for j in range(4):
                net.zero_grad()
                z=net(torch.randn(12,7,dtype=dtype))
                nn.functional.cross_entropy(z,torch.randint(4,(12,))).backward()
                op.step(.1)
            book,s=op.close()
            assert s["carried"]==(2 if t else 0)
            assert s["limits"]["relative_error"]<1.e-12 and s["limits"]["rounding_error"]<1.e-12
            for param,expected in ((net[0].weight,t+1),(net[-1].weight,1)):
                prof=book[id(param)][1]
                assert abs(float(unpack(prof,*param.shape)[0].sum())-expected)<1.e-10
            assert not torch.equal(before[0],net[0].weight)
        summary.append(dict(mode=name,gain=s["budget"]["gain"],ratio=s["budget"]["ratio"],
                            actual_error=s["limits"]["rounding_error"]))
    return dict(duplicate_error=diff,checks=summary)


if __name__=="__main__":
    z=test()
    print(z)
    Path("checks.json").write_text(json.dumps(z,indent=2)+"\n")
