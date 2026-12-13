"""Compare direct components to an independent optimizer fed the same gradients."""
import copy
import torch
from ledger import Ledger,Controller,flat

torch.manual_seed(503)
device="cuda" if torch.cuda.is_available() else "cpu"
for factory in (torch.optim.Adam,torch.optim.AdamW):
    for with_moment in (False,True):
        ps=[torch.nn.Parameter(torch.randn(*d,device=device,dtype=torch.float64)) for d in [(7,3),(3,2,2,3)]]
        opt=factory(ps,lr=.001,weight_decay=0.)
        ref=copy.deepcopy(opt)
        qs=ref.param_groups[0]["params"]
        hist=Ledger(ps,opt)
        ctrl=Controller(ps,opt,"teacher",10,5,hist)
        for j in range(1,31):
            if j in (6,11,26):
                prev=flat(ps)
                current,other=hist.compare(lambda:flat(ps))
                assert torch.equal(current,prev) and torch.equal(flat(ps),prev)
                assert torch.allclose(other,flat(qs),rtol=0,atol=1.e-12)
                hist.intervene(with_moment)
                assert torch.allclose(flat(ps),flat(qs),rtol=0,atol=1.e-12)
            for p,q in zip(ps,qs):
                p.grad=torch.randn_like(p)
                q.grad=p.grad.clone()
            before=flat(ps)
            if j<=20:
                ctrl.begin(j)
            opt.step()
            ref.step()
            if j<=20:
                ctrl.apply(before,[torch.randn_like(p) for p in ps],j)
            else:
                hist.coast(j)
            assert torch.allclose(flat(ps)-hist.r,flat(qs),rtol=0,atol=1.e-12)
            m0=flat([ref.state[p]["exp_avg"] for p in qs])
            m1=flat([opt.state[p]["exp_avg"] for p in ps])
            assert torch.allclose(m1-hist.p,m0,rtol=0,atol=1.e-12)
            assert all(torch.equal(ref.state[q]["exp_avg_sq"],opt.state[p]["exp_avg_sq"]) for p,q in zip(ps,qs))
        assert ctrl.finish()["changed"]>0 and hist.n==30
print("matched optimizer, both rollback conditions and unforced tail agree on",device)
