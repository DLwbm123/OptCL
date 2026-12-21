"""Verify the two limits, a partially active group, state transfer and parameter growth."""
from copy import deepcopy
import torch
from torch import nn
from optimizer import ContextMetric,DualMetric,factor
from matrix_pool_v236.optimizer import PooledMetric

torch.manual_seed(110731)
torch.set_num_threads(1)
for strength in (0.,.4,1.):
    trunk = nn.Sequential(nn.Linear(40,42),nn.Tanh(),nn.Linear(42,36))
    if strength:
        with torch.no_grad():
            for p in trunk.parameters():
                if p.ndim==2:
                    p.copy_(torch.randn(p.size(0),2)@torch.randn(2,p.size(1))*.06)
    a,b = trunk,deepcopy(trunk)
    past = [{},{}]
    for t in range(3):
        u = nn.Linear(36,10)
        v = deepcopy(u)
        op = ContextMetric([*a.parameters(),*u.parameters()],prior=80,span=4)
        if strength:
            base = DualMetric([*b.parameters(),*v.parameters()],weight=strength,prior=80,span=4)
        else:
            base = PooledMetric([*b.parameters(),*v.parameters()],prior=80,span=4)
        for opt,state in zip((op,base),past):
            opt.state.update(state)
            if strength==.4:
                for p in opt.param_groups[0]["params"]:
                    if p.ndim>1 and p.size(0)>10:
                        opt.state[p]["score"].fill_(.4/80)
        if strength==.4:
            base.param_groups[0]["weight"] = factor(op.state,op.param_groups[0])
        for i in range(15):
            x = torch.randn(8,40)
            y = torch.randint(10,(8,))
            for m,q,opt in ((a,u,op),(b,v,base)):
                opt.zero_grad()
                nn.functional.cross_entropy(q(m(x)),y).backward()
                opt.step()
            assert all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters()))
            assert torch.equal(u.weight,v.weight)
            if i==7:
                saved = deepcopy(op.state_dict())
                op = ContextMetric([*a.parameters(),*u.parameters()])
                op.load_state_dict(saved)
        result = op.finish_task()
        base.finish_task()
        assert abs(result["context"][0]-strength)<1.e-6
        assert bool(result.get("dual"))==bool(strength)
        past = [{p:r.state[p] for p in m.parameters()} for m,r in ((a,op),(b,base))]
print("Exact parity at absent, partial and strong prior support over 135 updates")
