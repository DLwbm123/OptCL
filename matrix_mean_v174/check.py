"""Check averaged patch statistics and exact restricted stationarity on CPU."""
import json
import torch
from torch.nn import Conv2d
from torch.nn.functional import unfold
from moment import input_sum,project
from geometry import cubic

torch.manual_seed(86318)
torch.set_num_threads(1)
err=[]
for stride,k,padding in [(1,3,1),(2,3,1),(2,1,0)]:
    layer=Conv2d(3,10,k,stride=stride,padding=padding).double()
    x=torch.randn(8,3,16,16,dtype=torch.float64)
    expected=unfold(x,k,padding=padding,stride=stride).mean((0,2))
    z,n=input_sum(layer,x)
    err.append(float((z/n-expected).abs().max()))
assert max(err)<1e-12
residual=[]
for m,n in [(10,16),(16,10),(8,8)]:
    u=torch.randn(3,n,1,dtype=torch.float64)
    u=u/u.norm(dim=-2,keepdim=True)
    g=torch.randn(3,m,n,dtype=torch.float64)
    gp=project(g,u)
    scale=min(m,n)/gp.square().sum((-1,-2),keepdim=True)
    a,b=torch.linalg.eigh((gp@gp.mT)*scale)
    d=-.1*((b*cubic(a)[:,None])@b.mT)@gp
    kkt=project(.1*g+d+scale*(d@d.mT)@d/.01,u)
    residual.extend([float(kkt.abs().max()),float((d@u).abs().max())])
assert max(residual)<1e-12
print(json.dumps(dict(average_patch=max(err),dense_residual=max(residual))))
