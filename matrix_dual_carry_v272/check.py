"""KKT tests and trajectory equivalence at entry, across reloads and when disabled."""
from copy import deepcopy
import torch
from torch import nn
from optimizer import CarryMetric,AdaptiveMetric,carry

torch.manual_seed(32123)
torch.set_num_threads(1)
worst = 0.
interior = [0,0]
for i in range(128):
    entry = torch.randn(7,12,dtype=torch.double)*(.1 if i%2 else 2.)
    x = torch.randn(15,7,12,dtype=entry.dtype)
    x -= x.mean(1,keepdim=True)
    a,e,radius,prior=x.sum(0),x.square().sum(),.8*7**.5,float(i)
    z,f,rate,s = carry(a,e,entry,prior,radius,2.5)
    interior[int(s>rate)]+=1
    assert s>=rate>=prior and z.norm()<=radius+1.e-12
    residual = (s*z-f).norm()+((s-rate)*(radius-z.norm())).abs()+z.sum(0).norm()
    worst=max(worst,float(residual))
    torch.testing.assert_close(z,carry(a*7.,e*49.,entry,prior*7.,radius,2.5)[0])
assert min(interior)>0 and worst<1.e-10
print("active set counts and maximum error",interior,worst)

for mode in ("off","on","scratch"):
    a = nn.Sequential(nn.Linear(16,24),nn.GELU(),nn.Linear(24,18),nn.GELU(),nn.Linear(18,7))
    if mode!="scratch":
        with torch.no_grad():
            for p in (a[0].weight,a[2].weight):
                p.copy_(torch.randn(p.size(0),2)@torch.randn(2,p.size(1))*.08)
    b = deepcopy(a)
    op = CarryMetric(a.parameters(),prior=80,span=3,carry=mode!="off")
    alt = AdaptiveMetric(b.parameters(),prior=80,span=3)
    for t in range(4):
        if t==1 and mode=="on":
            alt=CarryMetric(b.parameters())
            alt.load_state_dict(deepcopy(op.state_dict()))
        for i in range(22):
            x,y = torch.randn(9,16),torch.randint(7,(9,))
            for model,opt in ((a,op),(b,alt)):
                opt.zero_grad()
                nn.functional.cross_entropy(model(x),y).backward()
                opt.step()
            assert all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters(),strict=True))
            if i==8:
                new=CarryMetric(a.parameters())
                new.load_state_dict(deepcopy(op.state_dict()))
                op=new
        info=op.finish_task()
        alt.finish_task()
        assert len(info["anchors"])==int(mode=="on" and t>0)
        assert len(info["curvature"])==int(mode=="on")
        assert not any(k in s for s in op.state.values() for k in ("total","entry","force_sum"))
        for v in info["anchors"]:
            assert v[0]<=v[1] and v[7]<1.00001 and max(v[-4:])<.001
print("264 matching steps, 12 reloads, no extra dense state across stages")
