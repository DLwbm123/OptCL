from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from response_optimizer.readout import JointReadout
from metric import geometry,operator,F,gram
from cifar100_pairs_v90.pairwise import build

torch.set_num_threads(1)
torch.manual_seed(603)
errors=[]
for k in (10,20,50,90,100):
    d=64
    y=torch.arange(k).repeat_interleave(15)
    x=torch.randn(len(y),d,dtype=torch.double)+torch.randn(k,d,dtype=torch.double)[y]
    h=JointReadout(d,100,"cpu")
    h.observe(x,y,k)
    v,b,m=geometry(h)
    if k>10:
        p,l=build(h)
        a=p["linear"]
        torch.testing.assert_close(a[0],v.T*l["scale"])
        torch.testing.assert_close(a[1],b*l["scale"])
    z=F.normalize(x,dim=1).reshape(k,-1,d).mean(1)@v+b
    torch.testing.assert_close(z.diag()[:,None]-z,m)
    steps=torch.randn(3,32,d,dtype=torch.double)
    i,j=torch.triu_indices(k,k,offset=1)
    for mode in ("pair","uniform","internal"):
        u,w=operator(v,m,mode)
        rows=steps@u
        q=steps@v
        explicit=(q[:,:,i]-q[:,:,j])*w[i,j].sqrt()
        a,c=gram(rows,rows),gram(explicit,explicit)
        errors.append(float((a-c).abs().max()/c.abs().max()))
print("15 pair systems vs explicit margin changes and class-center margins",max(errors))
assert max(errors)<1.e-8
