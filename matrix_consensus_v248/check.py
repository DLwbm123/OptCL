"""Compare the thin consensus to explicit PSDs; test the data-independent interface."""
import torch
from torch import nn
from copy import deepcopy
from optimizer import nystrom,support,update,random_pair,consensus,ConsensusMetric,SplitMetric

torch.set_num_threads(1)
torch.manual_seed(1244)
worst = 0.
for d,k in [(9,5),(13,6),(5,5)]:
    systems = []
    for _ in range(2):
        y = torch.randn(d,14,dtype=torch.double)
        c = y@y.T/y.square().sum()
        omega = torch.randn(d,k,dtype=torch.double)
        u,s = nystrom(omega,c@omega)
        ref = c@omega@torch.linalg.solve(omega.T@c@omega,omega.T@c)
        approx = (u*s.square())@u.T
        worst = max(worst,float((ref-approx).abs().max()))
        assert torch.linalg.eigvalsh(c-approx).min()>-1.e-10
        systems.append((u,s))
    a,b = systems
    for x,y in [(a,b),(b,a)]:
        h = support(x,y,1.)
        aa = (x[0]*x[1])@x[0].T
        bb = (y[0]*y[1].square())@y[0].T
        ref = aa@torch.linalg.solve(bb+torch.eye(d,dtype=torch.double)/d,bb)@aa
        worst = max(worst,float((h@h.T-ref).abs().max()))
        assert torch.linalg.eigvalsh(aa@aa-h@h.T).min()>-1.e-10
assert worst<1.e-10
for shared in [True,False]:
    generator = torch.Generator().manual_seed(424)
    w = torch.eye(10,dtype=torch.double)
    pair = random_pair(w,10,4,generator)
    for j in range(4):
        g = w[:,[int(not shared and j%2==1)]]
        update(g,pair,w.new_tensor(float(j%2)))
    a,info = consensus(pair,w.new_full((2,),2.),None,2,1.)
    assert abs(info[1]-(10/11 if shared else 0.))<1.e-10

p = nn.Parameter(torch.randn(24,8))
q = nn.Parameter(p.detach().clone())
op,ref = ConsensusMetric([p],span=2),SplitMetric([q],span=2)
for t in range(3):
    for i in range(13):
        p.grad = q.grad = torch.randn_like(p)
        before = torch.random.get_rng_state()
        op.step()
        assert torch.equal(before,torch.random.get_rng_state())
        if not t:
            ref.step()
            assert torch.equal(p,q)
        if i==6:
            o = ConsensusMetric([p])
            o.load_state_dict(deepcopy(op.state_dict()))
            op = o
    data = op.finish_task()
    assert "probe_a" not in op.state[p]
    assert sum(data["consensus"][0][2:4])==13.
print("Dense and PSD errors, disjoint directions, RNG, first task and state passed",worst)
