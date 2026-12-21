"""Check the telescoping budget, saturated ranks, and an actual trajectory."""
import copy
import torch
from torch import nn
from optimizer import CapacityMetric,compress_to_budget
from matrix_split_v230.optimizer import SplitMetric

torch.set_num_threads(1)
torch.manual_seed(3121)
for cap in [4,16,24]:
    old = None
    target = torch.zeros(16,16,dtype=torch.double)
    error = 0.
    for t in range(1,31):
        x = torch.randn(16,4)*.03
        target.add_(x.double()@x.double().T)
        budget = .5/(2*128*t*(t-1)) if t>1 else 0.
        old,delta,tail = compress_to_budget(old,x,cap,budget)
        error += delta
        real = torch.linalg.matrix_norm(target-old.double()@old.double().T,ord=2)
        assert real <= error+1.e-9
        if tail>budget+1.e-12:
            assert old.size(1)==cap
        if cap>=16:
            assert 2*128*error<=.501
    assert old.size(1)<=cap
net = nn.Sequential(nn.Linear(17,16),nn.ReLU(),nn.Linear(16,9))
twin = copy.deepcopy(net)
opt = CapacityMetric(net.parameters(),span=2,capacity=5,rank=2)
ref = SplitMetric(twin.parameters(),span=2,rank=2)
for t in range(8):
    for k in range(14):
        x = torch.randn(20,17)
        for model,o in [(net,opt),(twin,ref)]:
            o.zero_grad()
            model(x).square().mean().backward()
            o.step()
        if t<2:
            assert all(torch.equal(p,q) for p,q in zip(net.parameters(),twin.parameters(),strict=True))
    out = opt.finish_task()
    ref.finish_task()
    assert all(r[0]==t+1 and max(r[1:3])<=5 for r in out["ranks"])
    assert out["peaks"]["bound"]<.501
    if t==3:
        new = CapacityMetric(net.parameters())
        new.load_state_dict(copy.deepcopy(opt.state_dict()))
        opt = new
print("Thirty merges, full and saturated rank, paired prefix and eight-task state passed.")
