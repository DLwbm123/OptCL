"""Exercise dense, rank-deficient, insufficient precision and transfer paths."""
from copy import deepcopy
import torch
from torch import nn
from optimizer import GeometryMetric,DualMetric,response


torch.manual_seed(5191)
torch.set_num_threads(1)
gaps,errors,accepted = [],[],0
for k,n in ((1,8),(8,8),(8,32),(4,7)):
    for i in range(30):
        z = torch.randn(10,n,dtype=torch.double)
        z -= z.mean(0)
        x = torch.randn(1+i%16,n,dtype=torch.double)
        c = x.T@x/x.square().sum()
        omega = torch.randn(n,k,dtype=torch.double)/(k**.5)
        y = c@omega
        eye = torch.eye(k,dtype=torch.double)
        ridge = .001
        p = y@torch.linalg.solve(omega.T@y+ridge*eye,y.T)
        assert torch.linalg.eigvalsh(c-p)[0]>=-1.e-11
        exact = z@torch.linalg.inv(torch.eye(n,dtype=z.dtype)+16.*p)
        exact *= z.norm()/exact.norm()
        for steps in (0,10,17):
            out,d = response(z,omega,y,eye,16.,ridge,steps,.001)
            if not bool(d[1]):
                assert torch.equal(out,z)
                continue
            accepted += 1
            err = (out-exact).norm()/z.norm()
            gaps.append(float(err-d[4]))
            if steps==17:
                errors.append(float(err))
            assert out.mean(0).norm()<1.e-12 and abs(out.norm()-z.norm())<1.e-10
assert len(errors)>=118 and max(gaps)<1.e-10
print("Accepted, accurate at 17, maximum bound excess and error",accepted,len(errors),max(gaps),max(errors))

for strength in (0.,16.):
    left = nn.Linear(28,10)
    right = deepcopy(left)
    fresh = GeometryMetric(left.parameters(),pressure=strength)
    orig = DualMetric(right.parameters())
    for t in range(2):
        for i in range(24):
            x = torch.randn(22,28)
            y = torch.randint(10,(22,))
            rng = torch.random.get_rng_state()
            for layer,opt in ((left,fresh),(right,orig)):
                opt.zero_grad()
                nn.functional.cross_entropy(layer(x),y).backward()
                opt.step()
            assert torch.equal(torch.random.get_rng_state(),rng)
            if strength==0.:
                assert torch.equal(left.weight,right.weight)
            if i==11:
                op = GeometryMetric(left.parameters())
                op.load_state_dict(deepcopy(fresh.state_dict()))
                fresh = op
        rec = fresh.finish_task()
        orig.finish_task()
        assert all("observed" not in s for s in fresh.state.values())
        if t==0 and strength:
            a = rec["rotation"][0]
            assert a[0]==a[1]==24 and a[2]>0. and max(a[3:5]+a[6:])<.001
        else:
            assert "rotation" not in rec
print("Inactive branch, independent projection RNG, checkpoint and boundary passed")
