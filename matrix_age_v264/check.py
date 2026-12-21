"""Check equality to direct replacement of the aggregate history variable."""
import torch
from torch import nn
from copy import deepcopy
from optimizer import AgeMetric,CompetitionMetric

torch.manual_seed(5201)
torch.set_num_threads(1)
for inc in (0.,.25):
    left = nn.Linear(24,28)
    with torch.no_grad():
        left.weight.copy_(torch.randn(28,2)@torch.randn(2,24)*.08)
    right = deepcopy(left)
    carry = [{},{}]
    for t in range(4):
        a = nn.Linear(28,10)
        b = deepcopy(a)
        age = AgeMetric([*left.parameters(),*a.parameters()],increment=inc,span=3)
        ref = CompetitionMetric([*right.parameters(),*b.parameters()],span=3)
        for op,state in zip((age,ref),carry):
            op.state.update(state)
        if t:
            ref.state[right.weight]["cumulative"] = t*inc
        for j in range(11):
            x,y = torch.randn(10,24),torch.randint(10,(10,))
            for l,h,opt in ((left,a,age),(right,b,ref)):
                opt.zero_grad()
                nn.functional.cross_entropy(h(l(x)),y).backward()
                opt.step()
            assert torch.equal(left.weight,right.weight) and torch.equal(a.weight,b.weight)
        report = age.finish_task()
        ref.finish_task()
        assert abs(report["response"][0][0]-t*inc)<1.e-6
        assert report["ages"][0][2]==(t+1)*inc
        carry = [{p:op.state[p] for p in l.parameters()} for op,l in ((age,left),(ref,right))]
print("Repeated parameter changes and fixed exposure verified over 88 steps")
