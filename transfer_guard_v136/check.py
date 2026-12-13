"""Check the derivative, sign constraint and exact rotation on toy inputs."""
import torch
from common import planes, axes_for
from solve import slopes, signals
from rotate import transform

torch.set_num_threads(1)
torch.manual_seed(123)
for k in range(20):
    d=torch.randn(8,13,dtype=torch.float64,device="cuda")
    mats=[(None,None,d)]
    pairs=planes(mats,k)
    g=torch.randn_like(d)
    a=slopes(mats,pairs,[g])
    b=slopes(mats,pairs,[torch.randn_like(d)]) if k else -a
    r=torch.cat([r for pair in pairs for _,_,r in pair])
    recipes=signals(a,b,-b,r)
    for name,row in recipes.items():
        s=row["s"].to(a)
        assert name=="plain" or b@s<=0
        assert name!="plain" or a@s<=0
        axes=axes_for(pairs,s)[0]
        q=transform(d,axes,"s","both",10.)
        assert torch.allclose(torch.linalg.svdvals(d),torch.linalg.svdvals(q),atol=1e-10)
        h=1e-5
        diff=transform(d,axes,"s","both",h)-transform(d,axes,"s","both",-h)
        est=(diff*g).sum()/(2*h*torch.pi/180/2**.5)
        assert abs(float(a@s-est))<1.e-6
print("80 verified")
