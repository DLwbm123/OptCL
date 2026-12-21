"""Compare limiting trajectories to the two original update kernels."""
import torch
from torch import nn
from copy import deepcopy
from optimizer import AdaptiveMetric,CompetitionMetric
from matrix_split_v230.optimizer import SplitMetric


torch.manual_seed(4404)
torch.set_num_threads(1)
for supported in (False,True):
    m = nn.Sequential(nn.Linear(24,36),nn.GELU(),nn.Linear(36,18))
    if supported:
        with torch.no_grad():
            for p in m.parameters():
                if p.ndim>=2:
                    p.copy_(torch.randn(p.size(0),2)@torch.randn(2,p.size(1))*.07)
    q = deepcopy(m)
    past = [{},{}]
    for t in range(3):
        a = nn.Linear(18,8)
        b = deepcopy(a)
        op = AdaptiveMetric([*m.parameters(),*a.parameters()],prior=80,span=3)
        baseline = (CompetitionMetric if supported else SplitMetric)([*q.parameters(),*b.parameters()],
                                                                    prior=80 if supported else 128,span=3)
        for optimizer,state in zip((op,baseline),past):
            optimizer.state.update(state)
        for i in range(18):
            x,y = torch.randn(8,24),torch.randint(8,(8,))
            for model,layer,opt in ((m,a,op),(q,b,baseline)):
                opt.zero_grad()
                nn.functional.cross_entropy(layer(model(x)),y).backward()
                opt.step()
            for x,y in zip([*m.parameters(),*a.parameters()],[*q.parameters(),*b.parameters()],strict=True):
                assert torch.equal(x,y)
            if i==6:
                newer = AdaptiveMetric([*m.parameters(),*a.parameters()])
                newer.load_state_dict(deepcopy(op.state_dict()))
                op = newer
        data = op.finish_task()
        baseline.finish_task()
        assert data["context"]==[float(supported)]
        assert bool(data["response"])==supported
        past = [{p:opt.state[p] for p in layer.parameters()} for layer,opt in ((m,op),(q,baseline))]
print("108 identical updates across two limits and six end-of-stage compressions")
