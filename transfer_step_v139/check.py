"""Enumerate every one-plane decision, then test grouped convolutional proposals."""
import torch
from turn import Proposal
from math import cos,sin,radians
torch.manual_seed(139)
q=radians(10)
count=0
for shape in [(2,5),(5,2),(6,3,3,3),(7,9)]:
    for i in (1,2):
        for variant in ("step","random","free"):
            params=[torch.randn(*shape,device="cuda") for _ in range(3)]
            start=[p.clone() for p in params]
            proxy=[torch.randn_like(p) for p in params]
            for p in params:
                p.grad=torch.randn_like(p)
                p.add_(torch.randn_like(p)*.05)
            raw=[p.clone() for p in params]
            engine=Proposal(params,10,variant,139)
            engine.apply(start,proxy,i)
            metrics=engine.finish()
            if variant!="free":
                assert sum(float(((p-a)*p.grad).sum()) for p,a in zip(params,raw))<=1e-6
            for p,a,v,h in zip(params,raw,start,proxy):
                sv=lambda x:torch.linalg.svdvals((x-v).flatten(1).double())
                assert torch.allclose(sv(p),sv(a),atol=1e-6)
                if shape[i-1]==2 and len(shape)==2 and variant=="step":
                    d=a-v
                    J=torch.tensor([[0.,-1.],[1.,0.]],device=p.device)
                    w=J@d if i==1 else d@J.T
                    choices=[d,d*cos(q)+w*sin(q),d*cos(q)-w*sin(q)]
                    feasible=[u for u in choices if ((u-d)*p.grad).sum()<=0]
                    best=min(float(((u-d)*h).sum()) for u in feasible)
                    assert abs(float(((p-a)*h).sum())-best)<1.e-6
                count+=1
print("checked",count)
