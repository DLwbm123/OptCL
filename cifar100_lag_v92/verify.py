from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from pending import summarize,finish,angle,F
from response_optimizer.readout import JointReadout

torch.set_num_threads(1)
torch.manual_seed(6911)
errors=[]
for d in (16,33,128):
    h=JointReadout(d,100,"cpu")
    full=torch.empty(0,d,dtype=torch.double)
    y=torch.empty(0,dtype=torch.long)
    for j in range(10):
        x=torch.randn(120,d,dtype=torch.double)
        labels=torch.arange(j*10,(j+1)*10).repeat_interleave(12)
        probe=torch.randn_like(x)
        dest=probe+.4*torch.randn_like(probe)
        q=angle(probe,dest,labels,j%2==1)
        copy=h.gram.clone()
        h=finish(h,summarize(x,labels),q)
        full=torch.cat((full@q,F.normalize(x,dim=1)))
        y=torch.cat((y,labels))
        ref=JointReadout(d,100,"cpu")
        ref.observe(full,y,10*(j+1))
        for key in ("rhs","gram","counts","coef","intercept"):
            errors.append(float((getattr(h,key)-getattr(ref,key)).abs().max()))
        errors.append(float((h(probe)-ref(probe)).abs().max()))
print("30 transfers, explicit rotated features vs delayed moments",max(errors))
assert max(errors)<1.e-8
