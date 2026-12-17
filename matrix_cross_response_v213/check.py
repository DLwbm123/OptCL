"""Exercise the bare optimizer and the graph-friendly block adapter without any buffer."""
import copy
import json
import inspect
from pathlib import Path
from types import SimpleNamespace as Args
import torch
from torch import nn
from subspace import MatrixOptimizer,Rule,factors,unit,outer
from bundle import Operator
from adapter import Spectral


def demo(mode):
    torch.manual_seed(811)
    network=nn.Sequential(nn.Linear(7,12),nn.ReLU(),nn.Linear(12,12),nn.Tanh(),nn.Linear(12,4))
    other=copy.deepcopy(network)
    opt=MatrixOptimizer(network.parameters(),mode,2)
    state=None
    plan=dict(rate=.1,target=.0002)
    errors=[]
    for stage in range(3):
        op=Operator(other,stage,plan,mode,2,state)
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


def certify(mode):
    torch.manual_seed(884)
    trials=[]
    for m,n in [(12,6),(5,9),(1,11)]:
        w=torch.randn(7,m,n,dtype=torch.float64)
        b=unit(torch.randn(7,n,dtype=w.dtype))
        a=unit(torch.randn_like(b))
        a=torch.where((a*b).sum(-1,keepdim=True)<0,-a,a)
        g=outer(torch.randn(7,m,dtype=w.dtype),a)
        v,u,c,valid=factors(w,g,b)
        exact=outer(unit((w@(a-b).unsqueeze(-1)).squeeze(-1)),unit(a+b))
        error=float((outer(v,u)-exact).abs().max())
        assert valid.all() and error<1.e-10
        for t in (torch.zeros_like(g),outer(torch.ones_like(w[:,:,0]),b)):
            assert not factors(w,t,b)[-1].any()
        # Sign flips and permutations on both sides. A line has no chosen sign.
        l,r=torch.randperm(m),torch.randperm(n)
        q=torch.sign(torch.randn(m,n,dtype=w.dtype))
        sign=q[:,:1]*q[:1,:]
        def transform(x):
            return x[:,l][:,:,r]*sign
        one=Rule(w,mode,36,b)
        other=Rule(transform(w),mode,36,-b[:,r]*q[:1,:])
        largest=0.
        active=0.
        violation=0.
        for j in range(19):
            g=g if j%2 else torch.randn_like(w)
            z,stats=one.update(w,g,.1,.1,.0002)
            z2,_=other.update(transform(w),transform(g),.1,.1,.0002)
            largest=max(largest,float((transform(z)-z2).abs().max()))
            violation=max(violation,float(stats[:,7].max()),float(-stats[:,4].min()))
            active=max(active,float(stats[:,9].max()))
            w=z
        first=one.export(19)
        second=other.export(19)
        expected=first[:,r]*q[:1,:]
        gram=float((outer(expected,expected)-outer(second,second)).abs().max())
        assert largest<1.e-9 and gram<1.e-9 and violation<1.e-9
        assert (active>0)==(mode=="active")
        trials.append(dict(shape=[m,n],rank_one=error,flip=largest,history=gram,
                           violation=violation,largest_target=active))
    return trials


if __name__=="__main__":
    torch.set_num_threads(1)
    assert tuple(inspect.signature(Rule.update).parameters)==("self","w","g","lr","base","rms")
    result={m:dict(demo=demo(m),tests=certify(m)) for m in ("passive","active")}
    Path("checks.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    print([x["demo"] for x in result.values()])
