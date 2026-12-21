"""Compare against primal Dykstra projections and test optimizer lifecycle."""
from copy import deepcopy
import math
import torch
from optimizer import RowDual,AdaptiveMetric,constrained,ball


def primal(v,mu):
    x = v/mu
    a,b = torch.zeros_like(x),torch.zeros_like(x)
    for i in range(800):
        q = x+a
        y = q-q.mean(0,keepdim=True)
        a = q-y
        new = ball(y+b)
        b = y+b-new
        err = (new-x).norm()
        x = new
        if i>=10 and err<2.e-14 and x.mean(0).norm()<1.e-13:
            return x
    raise ArithmeticError("reference not converged")


torch.set_num_threads(1)
torch.manual_seed(30175)
torch.set_default_dtype(torch.float64)
fallback,errors,excess = 0,[],[]
for m,n in ((3,5),(10,4),(10,32),(24,10)):
    for j in range(25):
        z = torch.randn(m,n)
        if j%3==2:
            z[:1]*=6.
        z -= z.mean(0,keepdim=True)
        r = z.norm()/math.sqrt(m)
        y = primal(z/r,.5)*r
        for it in (1,26):
            ans,c = constrained(z,.5,it,.005)
            if not bool(c[1]):
                assert torch.equal(ans,z)
                fallback += 1
                continue
            err = (ans-y).norm()/z.norm()
            assert ans.norm(dim=1).max()<=r+1.e-12
            assert ans.sum(0).norm()<1.e-11
            if it==26:
                errors.append(float(err))
            excess.append(float(err-c[6]))
assert len(errors)>80 and max(excess)<1.e-10 and fallback>80
assert not constrained(z*0.,.5,26,.005)[0].count_nonzero()
print("100 systems, accepted at 26, max error, bound excess and fallbacks",len(errors),
      max(errors),max(excess),fallback)

for locked in (True,False):
    net = torch.nn.Linear(12,7)
    other = deepcopy(net)
    opt = RowDual(net.parameters(),condition=locked)
    ref = AdaptiveMetric(other.parameters(),condition=locked)
    for phase in range(2):
        for t in range(22):
            x = torch.randn(18,12)
            y = torch.randint(7,(18,))
            for model,op in ((net,opt),(other,ref)):
                op.zero_grad()
                torch.nn.functional.cross_entropy(model(x),y).backward()
                op.step()
            if locked:
                assert torch.equal(net.weight,other.weight)
            if t==10:
                new = RowDual(net.parameters())
                new.load_state_dict(deepcopy(opt.state_dict()))
                opt = new
        info = opt.finish_task()
        ref.finish_task()
        if not locked and not phase:
            values = info["row_stats"][0]
            assert values[0]==22 and values[1]>18 and values[5]>0.
        else:
            assert not info["row_stats"]
        assert all("row" not in s for s in opt.state.values())
print("88 updates, four mid-phase loads, deactivation and removal at boundaries passed")
