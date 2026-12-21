"""Check normalization, make zero handling explicit and reproduce the parent."""
from copy import deepcopy
import torch
from optimizer import choose,LeaderMetric,DualMetric

torch.manual_seed(128)
torch.set_num_threads(1)
for m,n in ((2,2),(9,14),(3,30)):
    for j in range(15):
        z,u = torch.randn(2,m,n,dtype=torch.double).unbind()
        if j==0:z.zero_()
        if j==1:u.zero_()
        t,ok = choose(z,u,0.,True)
        assert abs(z.norm()-t.norm())<1.e-12
        assert not ok or (t/t.norm()+u/u.norm()).norm()<1.e-12
        t,ok = choose(z,u,.35,False)
        assert not ok or (t/t.norm()-z/z.norm()).norm()<1.e-12
        assert not ok or abs(t.norm()-.35*m**.5)<1.e-12

original = torch.nn.Sequential(torch.nn.Linear(24,32),torch.nn.ReLU(),torch.nn.Linear(32,10))
for fixed,uniform in ((0.,False),(.35,False),(0.,True)):
    net,alt = deepcopy(original),deepcopy(original)
    mine = LeaderMetric(net.parameters(),fixed=fixed,uniform=uniform)
    parent = DualMetric(alt.parameters())
    for t in range(2):
        for _ in range(20):
            x,y = torch.randn(16,24),torch.randint(10,(16,))
            for m,op in ((net,mine),(alt,parent)):
                op.zero_grad()
                torch.nn.functional.cross_entropy(m(x),y).backward()
                op.step()
        a,b = mine.finish_task(),parent.finish_task()
        if not (fixed or uniform):
            assert all(torch.equal(p,q) for p,q in zip(net.parameters(),alt.parameters(),strict=True))
        if t==0:
            assert all(max(v[5],v[7])<1.e-5 for v in a["leader"])
            assert not fixed or all(v[6]<1.e-5 for v in a["leader"])
        else:
            assert "leader" not in a
        assert all(set(s)<={"left","right","previous","score"} for s in mine.state.values())
print("Matched components and zero cases passed. Original update reproduced.")
