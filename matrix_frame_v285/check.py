"""SVD reference, worst-case rank deficiency and adjoint error estimates."""
from copy import deepcopy
import math
import torch
from torch import nn
from optimizer import FrameMetric,AdaptiveMetric,frame,inverse_root


def exact(z,delta):
    m,n = z.shape
    rms = z.norm()/math.sqrt(m)
    v = (z-z.mean(0,keepdim=True))/rms.clamp_min(1.e-25)
    u,s,w = torch.linalg.svd(v,full_matrices=False)
    return math.sqrt(m/(m-1.))*rms*((u*(s/(s.square()+delta**2).sqrt()))@w)


torch.manual_seed(181024)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
errors=[]
bounds=[]
fallback=0
for m,n in ((2,11),(3,7),(10,512),(25,8),(64,64),(100,192)):
    eye = torch.eye(min(m,n))
    for i in range(24):
        z = torch.randn(m,n)
        if i%4==0:
            z=z[:,:1]@z[:1]
        elif i%4==1:
            z[0]*=32.
        elif i%4==2:
            z[1:3]=z[0]
        z=z-z.mean(0,keepdim=True)
        if z.norm()<1.e-15:
            z=torch.ones_like(z)
        alt = exact(z,.125)
        for k in (1,18):
            ans,report=frame(z,eye,.125,k,.001)
            if not report[1]:
                assert torch.equal(z,ans)
                fallback+=1
                continue
            err=(ans-alt).norm()/z.norm()
            assert err<=report[7]+1.e-10
            assert ans.norm(dim=1).max()<=z.norm()/math.sqrt(m)+1.e-10
            assert ans.mean(0).norm()<1.e-10
            assert max(report[-3:])<1.e-10
            if k==18:
                errors.append(float(err))
                bounds.append(float(report[7]))
    assert not frame(z*0.,eye,.125,18,.001)[0].count_nonzero()
assert len(errors)==144 and fallback>100
print("144 exact comparisons, max error and bound, short fallbacks",max(errors),max(bounds),fallback)

for smooth in (0.,.125):
    a=nn.Linear(13,7)
    b,c=deepcopy(a),deepcopy(a)
    op=FrameMetric(a.parameters(),condition=False,smooth=smooth)
    ref=AdaptiveMetric(b.parameters(),condition=False)
    alt=FrameMetric(c.parameters(),condition=False,smooth=smooth)
    for phase in range(2):
        for i in range(32):
            x,y=torch.randn(10,13),torch.randint(7,(10,))
            for model,opt in ((a,op),(b,ref),(c,alt)):
                opt.zero_grad()
                nn.functional.cross_entropy(model(x),y).backward()
                opt.step()
            assert all(torch.equal(p,q) for p,q in zip(a.parameters(),c.parameters()))
            if not smooth:
                assert all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters()))
            if i==15:
                alt=FrameMetric(c.parameters())
                alt.load_state_dict(deepcopy(op.state_dict()))
        result=op.finish_task()
        alt.finish_task()
        ref.finish_task()
        assert all("eye" not in s and "frame" not in s for s in op.state.values())
        assert len(result["frame"])==int(smooth>0. and phase==0)
print("128 optimizer updates, four restores and exact bypass")
