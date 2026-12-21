"""Check the null ratio exactly by orthogonality and by complete sign averaging."""
from itertools import product
from copy import deepcopy
import torch
from torch import nn
from optimizer import damping,VelocityMetric,LocalMetric

torch.set_num_threads(1)
torch.manual_seed(309)
for beta in (0.,.65,.85,.99):
    for t in range(1,10):
        coeff = (1.-beta)*beta**torch.arange(t,dtype=torch.double)
        obs = torch.tensor(list(product([-1,1],repeat=t)),dtype=torch.double)
        ref = (1-beta)*(1.+beta**t)/(1+beta)
        m2 = ((obs@coeff)**2).mean()
        torch.testing.assert_close(m2,coeff.sum()*ref,rtol=1.e-12,atol=1.e-14)
        gain,ratio = damping(m2,coeff.sum(),ref,.25)
        assert abs(float(ratio)-1.)<1.e-12 and abs(float(gain)-1.)<1.e-12
        if beta>0. and t>=2:
            _,r = damping(coeff.sum()**2,coeff.sum(),ref,.25)
            assert r>1.
            _,r = damping((obs[2**t//3]@coeff)**2,coeff.sum(),ref,.25)
            assert r<1.
for floor in (1.,.25):
    net = nn.Sequential(nn.Linear(18,48),nn.SiLU(),nn.Linear(48,6))
    twin = deepcopy(net)
    op = VelocityMetric(net.parameters(),floor=floor)
    ref = LocalMetric(twin.parameters())
    for t in range(2):
        for i in range(15):
            for p,q in zip(net.parameters(),twin.parameters(),strict=True):
                v = torch.randn_like(p) if i%2==0 else -p.grad
                p.grad = q.grad = v
            op.step()
            ref.step()
            if i==5:
                reload = VelocityMetric(net.parameters())
                reload.load_state_dict(deepcopy(op.state_dict()))
                op = reload
        stats = op.finish_task()
        ref.finish_task()
        assert all(a[4]>=15*floor-1.e-4 and a[4]<=15 for a in stats["velocity"])
        if floor==1.:
            assert all(torch.equal(p,q) for p,q in zip(net.parameters(),twin.parameters(),strict=True))
        else:
            assert all(r[4]<12 for r in stats["velocity"])
print("Exact reference on all binary signs through length 9, reversal, restart and identity checks passed.")
