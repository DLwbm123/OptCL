"""Compare the thin-factor cone solver against dense equality-constrained systems."""
import math
from copy import deepcopy
import torch
from torch import nn
from optimizer import cone,checks,penalty,solve,AdaptiveMetric,ResponseMetric
from matrix_split_v230.optimizer import factors


torch.manual_seed(12917)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
peak,bound,counts = [],[],[0]*4
for m,n in ((3,5),(4,4),(5,2)):
    for i in range(108):
        p,g,r = torch.randn(3,m,n)
        l = torch.linalg.qr(torch.randn(m,2)).Q*torch.rand(2)
        h = torch.linalg.qr(torch.randn(n,2)).Q*torch.rand(2)
        rho = 32.
        ct = factors(l,h,rho,p)
        if i<12:
            r = [g,-g,torch.zeros_like(g)][i%3]
        if i in (11,12):
            g.zero_()
        y = solve(p,ct)
        q,u,v,ok,joint = cone(p,y,g,r,ct)
        assert ok
        w = torch.randn_like(q)
        d,e,f,diag = checks(p,g,r,w,q,u,v,l,h,rho)
        eye = torch.eye(m*n)
        B = eye+rho*(torch.kron(l@l.T,torch.eye(n))+torch.kron(torch.eye(m),h@h.T))
        z = torch.linalg.solve(B,p.flatten())
        a = torch.stack([g.flatten(),r.flatten()])
        opts = []
        for active in ([],[0],[1],[0,1]):
            t = a[active]
            inv = torch.linalg.solve(B,t.T)
            dual = torch.linalg.pinv(t@inv)@(t@z)
            ans = z-inv@dual
            if (a@ans<=1.e-9).all() and (dual>=-1.e-9).all():
                opts.append(ans)
        assert opts
        err = (d.flatten()-opts[0]).norm()/p.norm()
        peak.append(float(err))
        bound.append(float(err-diag[-1]))
        counts[int(u>0.)+2*int(v>0.)] += 1
assert max(peak)<1.e-10 and max(bound)<1.e-10 and min(counts)>0
print("324 dense comparisons",counts,max(peak),max(bound))

for control in (True,False):
    a = nn.Sequential(nn.Linear(10,18),nn.LeakyReLU(),nn.Linear(18,5))
    b = deepcopy(a)
    op = ResponseMetric(a.parameters(),control=control,condition=False)
    ref = AdaptiveMetric(b.parameters(),condition=False)
    for phase in range(3):
        for i in range(24):
            x,y = torch.randn(8,10),torch.randint(5,(8,))
            for net,opt in ((a,op),(b,ref)):
                opt.zero_grad()
                nn.functional.cross_entropy(net(x),y).backward()
                opt.step()
            if not phase or not control:
                assert all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters()))
            if i==10:
                nxt = ResponseMetric(a.parameters())
                nxt.load_state_dict(deepcopy(op.state_dict()))
                op = nxt
        data = op.finish_task()
        ref.finish_task()
        if control and phase:
            assert len(data["cone"])==2
            for row in data["cone"]:
                d = dict(zip(data["cone_fields"],row))
                assert d["final"]<=d["energy"]+d["violation"]+1.e-8
                assert d["count"]==24 and d["fallback"]==0. and d["max_bound"]<1.e-4
        else:
            assert not data["cone"]
print("144 updates, six reloads, first stage, accumulated quadratic and disabled paths passed")
