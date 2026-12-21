"""Verify the constrained update against a dense KKT solve and a neutral run."""
from copy import deepcopy
import torch
from torch import nn
from optimizer import AnchorMetric,basis,projection,prox,PooledMetric

torch.manual_seed(4001)
torch.set_num_threads(1)
errors = []
active = 0
assert not basis(torch.randn(1,7).repeat(13,1)).count_nonzero()
for m,n in [(2,7),(9,3),(4,5)]:
    for _ in range(30):
        w,entry,g,y = torch.randn(4,m,n,dtype=torch.double)
        u = basis(entry)
        q = torch.kron(torch.full((m,m),1./m,dtype=torch.double),torch.eye(n,dtype=torch.double))
        q += torch.outer(u.ravel(),u.ravel())
        torch.testing.assert_close(q@q,q)
        torch.testing.assert_close(projection(w,u).ravel(),q@w.ravel())
        eta = float(torch.rand(()))*2.
        step,dual = prox(w,y,g,u,eta)
        a = torch.eye(m*n,dtype=torch.double)+eta*q
        b = y.ravel()-eta*(q@w.ravel())
        ref = torch.linalg.solve(a,b)
        if (g.ravel()@ref)>0.:
            active += 1
            k = torch.zeros(m*n+1,m*n+1,dtype=torch.double)
            k[:-1,:-1],k[-1,:-1],k[:-1,-1] = a,g.ravel(),g.ravel()
            ref = torch.linalg.solve(k,torch.cat((b,b.new_zeros(1))))[:-1]
        errors.append(float((ref-step.ravel()).abs().max()))
        assert (step*g).sum()<=1.e-11
assert max(errors)<1.e-11 and 0<active<len(errors)
print("KKT",active,len(errors),max(errors))
for pull in [0.,4.]:
    net = nn.Sequential(nn.Linear(20,36),nn.Tanh(),nn.Linear(36,9))
    with torch.no_grad():
        net[0].weight.copy_(torch.randn(36,3)@torch.randn(3,20))
    twin = deepcopy(net)
    op = AnchorMetric(net.parameters(),span=3,pull=pull)
    control = PooledMetric(twin.parameters(),span=3)
    for k in range(2):
        for step in range(12):
            x = torch.randn(10,20)
            y = torch.randint(9,(10,))
            for opt,model in [(op,net),(control,twin)]:
                opt.zero_grad()
                nn.functional.cross_entropy(model(x),y).backward()
                opt.step()
            if step==5:
                temp = AnchorMetric(net.parameters())
                temp.load_state_dict(deepcopy(op.state_dict()))
                op = temp
        stats = op.finish_task()
        control.finish_task()
        assert len(stats["anchor"])==1 and stats["anchor"][0][0]==1.
        assert (stats["anchor"][0][2]>0)==bool(pull)
        if not pull:
            assert all(torch.equal(p,q) for p,q in zip(net.parameters(),twin.parameters(),strict=True))
print("Correct zero penalty, structured matrix exclusion and reload.")
