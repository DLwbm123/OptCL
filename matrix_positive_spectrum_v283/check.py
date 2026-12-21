"""Check signed spectrum against dense projectors and an adversarial rank cutoff."""
from copy import deepcopy
import torch
from torch import nn
from optimizer import directions,update,PositiveMetric,AdaptiveMetric
from matrix_split_v230.optimizer import sketch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(80231)
worst=0.
seen=0
for m,n in ((4,23),(15,5),(6,6),(1,20),(31,11)):
    for j in range(30):
        d,r=torch.randn(2,m,n)
        k=1+j%min(m,n)
        a,kpis=directions(d,r,k)
        e,v=torch.linalg.eigh(d@d.T-r@r.T)
        u=v[:,-k:]
        exact=(u*e[-k:].clamp_min(0.))@u.T
        err=(a@a.T-exact).norm()/(d.square().sum()+r.square().sum())
        worst=max(worst,float(err))
        assert err<1.e-11
        original=d@d.T-r@r.T
        assert torch.allclose(kpis[4],(original-a@a.T).square().sum(),atol=1.e-10)
        assert torch.allclose(kpis[4]+kpis[3],original.square().sum(),atol=1.e-10)
        f,g,q,b=update(d,r,k)
        x,y,ref=sketch(d,r,k)
        assert min(q[0]-ref[0],b[0]-ref[1])>=-1.e-10
        seen+=1
d=torch.diag(torch.tensor([1.,3.,0.,0.]))
r=torch.diag(torch.tensor([0.,3.,0.,0.]))
assert sketch(d,r,1)[2][0]==0.
assert abs(update(d,r,1)[2][0]-1./19.)<1.e-12
assert update(d,d,1)[2][0]==0.
assert update(r*0.,r*0.,1)[2].count_nonzero()==0
print(seen,"signed spectra and normalized maximum error",worst)
for flag in (False,True):
    a=nn.Sequential(nn.Linear(15,7),nn.GELU(),nn.Linear(7,4))
    b,c=deepcopy(a),deepcopy(a)
    op=PositiveMetric(a.parameters(),condition=False,positive=flag)
    eq=PositiveMetric(b.parameters(),condition=False,positive=flag)
    ref=AdaptiveMetric(c.parameters(),condition=False)
    for phase in range(3):
        for t in range(38):
            x,y=torch.randn(8,15),torch.randint(4,(8,))
            for model,opt in ((a,op),(b,eq),(c,ref)):
                opt.zero_grad()
                nn.functional.cross_entropy(model(x),y).backward()
                opt.step()
            if t==17:
                eq=PositiveMetric(b.parameters())
                eq.load_state_dict(deepcopy(op.state_dict()))
            assert all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters()))
            if phase==0 or not flag:
                assert all(torch.equal(p,q) for p,q in zip(a.parameters(),c.parameters()))
        data=op.finish_task()
        eq.finish_task()
        ref.finish_task()
        assert len(data["signed"])==2*int(flag)
        if flag:
            for z,old in zip(data["signed"],data["prior_stats"]):
                assert z[3]==old[4] and z[9]==old[5]
                assert z[3]+1.e-10>=z[1] and z[9]+1.e-10>=z[2]
print("228 steps, six restores, neutral phase and disabled equivalence")
