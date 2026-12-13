from itertools import product
import numpy as np
import torch
from balance import optimize,choices

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(706)
rng = np.random.default_rng(81031)
checks = []
for n in (3,5,7):
    actions=np.array(list(product(range(3),repeat=n)))
    row=np.arange(n)
    for i in range(48):
        mask = rng.random((n,3))>.2
        x,y = rng.normal(size=(2,n,3))
        mask[:,0]=True
        x[:,0]=y[:,0]=0
        mask[0]=True
        x[0,1]=y[0,2]=1.
        if i in (0,1):
            x,y=x.copy(),x.copy() if i==0 else -x.copy()
            if i==1:
                y[0,2]=1.
        answers,info = optimize(x,y,mask)
        ok=mask[row,actions].all(1)
        subsets=actions[ok]
        a=x[row,subsets].sum(1)
        b=y[row,subsets].sum(1)
        opt=np.minimum(a/a.max(),b/b.max()).max()
        assert abs(info["capacity_old"]-a.max())<1.e-10
        assert abs(info["capacity_new"]-b.max())<1.e-10
        assert info["lower"]<=opt+1.e-10 and opt<=info["upper"]+1.e-10
        assert abs((a+b).max()-(x+y)[row,answers["fixed"]].sum())<1.e-10
        assert abs((a/a.max()+b/b.max()).max()-
                   (x/a.max()+y/b.max())[row,answers["normalized"]].sum())<1.e-10
        checks.append(float(opt-info["lower"]))
p = [torch.randn(*z,dtype=torch.float64,device=dev) for z in ((5,7),(8,3,3,3))]
d = torch.cat([v.flatten() for v in p])
for right in (True,False):
    for i in range(10):
        g,x,y = (torch.randn_like(d) for _ in range(3))
        ax,coords,facts = choices(p,d,g,x,y,10,right)
        w = ax.change(coords["maximin"])
        assert float(g@w)<=1.e-11
        if min(facts["capacity_old"],facts["capacity_new"])==0.:
            assert torch.count_nonzero(w)==0
        else:
            assert abs(min(-float(x@w)/facts["capacity_old"],-float(y@w)/facts["capacity_new"])-facts["lower"])<1.e-10
print("verified",len(checks),"exact maxima enclosed by the two bounds and 20 finite rotations",dev)
