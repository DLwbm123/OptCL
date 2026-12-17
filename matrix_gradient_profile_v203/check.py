"""Exercise the bare optimizer and the graph-friendly block adapter without any buffer."""
import copy
import json
import inspect
from pathlib import Path
from types import SimpleNamespace as Args
import torch
from torch import nn
from native import MatrixOptimizer,Rule,exposure
from adapter import Operator,Spectral


def demo(mode):
    torch.manual_seed(811)
    network=nn.Sequential(nn.Linear(7,12),nn.ReLU(),nn.Linear(12,12),nn.Tanh(),nn.Linear(12,4))
    other=copy.deepcopy(network)
    opt=MatrixOptimizer(network.parameters(),mode,4)
    state=None
    plan=dict(rate=.1,target=.0002)
    errors=[]
    for stage in range(3):
        op=Operator(other,stage,plan,mode,4,state)
        if not stage:
            original=copy.deepcopy(network)
            previous=Spectral(original,stage,plan)
        for _ in range(4):
            # Training examples are generated once for the current step only.
            x=torch.randn(12,7)+.2*stage
            target=torch.randint(4,(12,))
            opt.zero_grad()
            loss=nn.functional.cross_entropy(network(x),target)
            loss.backward()
            other.zero_grad()
            for p,q in zip(network.parameters(),other.parameters(),strict=True):
                q.grad=p.grad.detach().clone()
            if not stage:
                for p,q in zip(network.parameters(),original.parameters(),strict=True):
                    q.grad=p.grad.detach().clone()
                previous.step(.1)
            op.step(.1)
            opt.step()
            diff=max(float((p.detach()-q.detach()).abs().max()) for p,q in
                     zip(network.parameters(),other.parameters(),strict=True))
            assert diff<1.e-6
            errors.append(diff)
            if not stage:
                assert all(torch.equal(p,q) for p,q in zip(other.parameters(),original.parameters(),strict=True))
        opt.finish_task()
        state=[q.export(op.calls) for q in op.rules]
        op.finish()
        assert all(set(v)=={"profile"} and v["profile"].ndim==2 for v in opt.state.values())
        assert sum(z.numel() for z in state)==7+12+12
        assert not any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks for m in network.modules())
    return dict(rule=mode,stages=3,steps=12,profile_entries=31,max_error=max(errors))


def certificate(mode):
    torch.manual_seed(812)
    results=[]
    for m,n in [(12,6),(5,9)]:
        w=torch.randn(6,m,n,dtype=torch.float64)
        hist=exposure(torch.randn_like(w))
        rule=Rule(w,mode,36,hist)
        maximum=0.
        for _ in range(30):
            g=torch.randn_like(w)
            z,stats=rule.update(w,g,.1,.1,.0002)
            old,new=rule.response(w),rule.response(z)
            lhs=(new.square()-old.square()).sum(-1)
            rhs=((new-old).square()).sum(-1)
            maximum=max(maximum,float((lhs-rhs).max()))
            assert maximum<1.e-10 and stats[:,7].max()<=1.e-10
            assert ((g*(z-w)).sum((1,2))<=1.e-10).all()
            w=z
        u,_=rule.update(w,torch.zeros_like(w),.1,.1,.0002)
        assert torch.equal(u,w)
        results.append(dict(shape=[m,n],max_violation=maximum))
    return results


if __name__=="__main__":
    assert list(inspect.signature(Rule.update).parameters)==["self","w","g","lr","base","rms"]
    z={q:dict(demo=demo(q),geometry=certificate(q)) for q in ("origin","drift")}
    Path("checks.json").write_text(json.dumps(z,indent=2)+"\n")
    print(z)
