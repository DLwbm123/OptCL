"""Compare the two-constraint solver to exhaustive search for one plane."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path.cwd().parent/"transfer_step_v139"))
import torch
from turn import Proposal

torch.manual_seed(140)
theta=math.radians(10)
for i in range(40):
    d=torch.randn(2,12,device="cuda")
    h,g,f=[torch.randn_like(d) for _ in range(3)]
    w=torch.stack((-d[1],d[0]))
    options=[d,d*math.cos(theta)+w*math.sin(theta),d*math.cos(theta)-w*math.sin(theta)]
    valid=[p for p in options if ((p-d)*g).sum()<=0 and ((p-d)*f).sum()<=0]
    best=min(float(((p-d)*h).sum()) for p in valid)
    actual=d.clone()
    actual.grad=g
    opt=Proposal([actual],10,"joint",0)
    opt.apply([torch.zeros_like(d)],[h],1,[f])
    m=opt.finish()
    assert m["worst_full"]<=0 and m["worst"]<=0
    assert abs(float(((actual-d)*h).sum())-best)<1e-5
print("40 passed")
