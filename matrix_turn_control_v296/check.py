"""Check all five matched quantities and the vanishing free derivative."""
import math
from copy import deepcopy
import torch
from optimizer import TurnControl,ContrastMetric,center,gradient,turn,rotate,inner
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(259234)
total=0
worst=0.
for m,n in ((3,3),(10,512),(7,12),(10,4)):
    for j in range(80):
        w,g,d=torch.randn(3,m,n)
        if j%7==0:
            g.zero_()
        if j%9==0:
            w.zero_()
        _,v=gradient(w)
        t,valid,active,angle=turn(g,d,v,math.pi/6)
        if not active:
            assert torch.equal(t,d)
            continue
        x,ok,defect,r=rotate(w,g,d,t,v)
        if not ok:
            assert torch.equal(x,t)
            continue
        total+=1
        for gap in (abs(x.norm()-t.norm()),abs((x-d).norm()-(t-d).norm()),
                    abs(inner(x-t,g)),abs(center(w+x).norm()-center(w+t).norm()),
                    (x-t).mean(0).norm(),defect):
            worst=max(worst,float(gap))
        # Independent projection onto the centered linear constraints, via SVD.
        A=torch.stack([center(z).flatten() for z in (g,d,w)])
        P=torch.linalg.pinv(A)
        z=center(x).flatten()
        free=z-P@(A@z)
        assert abs(free.norm()-r)<1.e-9
        assert abs(free@v.flatten())<1.e-9
assert total>100 and worst<1.e-9
print("320 candidate problems,",total,"rotations, worst matching error",worst)
for dtype in (torch.float64,torch.float32):
    torch.set_default_dtype(dtype)
    model=torch.nn.Linear(12,6)
    other,reference=deepcopy(model),deepcopy(model)
    a=TurnControl(model.parameters())
    b=TurnControl(other.parameters())
    c=ContrastMetric(reference.parameters())
    for j in range(3):
        for t in range(23):
            u,v=torch.randn(10,12),torch.randint(6,(10,))
            for layer,opt in ((model,a),(other,b),(reference,c)):
                opt.zero_grad()
                torch.nn.functional.cross_entropy(layer(u),v).backward()
                opt.step()
            if j==0:
                assert torch.equal(model.weight,reference.weight)
            assert torch.equal(model.weight,other.weight)
            if t==8:
                b=TurnControl(other.parameters())
                b.load_state_dict(deepcopy(a.state_dict()))
        info=a.finish_task()
        b.finish_task()
        c.finish_task()
        if j:
            row=dict(zip(info["gram_fields"],info["gram"][0]))
            assert row["changed"]==row["active"]>0
            assert max(v for k,v in row.items() if k.startswith("peak_"))<.001
print("138 updates and six restores pass")
