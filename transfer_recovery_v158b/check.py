from pathlib import Path
import sys
import json
import runpy
import itertools
import numpy as np
import torch
from recovery import target,limits,admissible

root=Path(__file__).resolve().parent
parent=root.parent/"transfer_exchange_v158"
sys.path.insert(0,str(parent))
from allocation import values,utility,allocate


def check():
    dev="cuda" if torch.cuda.is_available() else "cpu"
    runpy.run_path(str(parent/"check.py"),run_name="__main__")
    z=torch.tensor([[1.,1.,1.,1.],[1.,1.,1.,1.],[2.,1.,-4.,0.],[.1,.2,.4,.1]],
                   device=dev,requires_grad=True)
    y=torch.tensor([0,2,2,2],device=dev)
    new=torch.tensor([0,2],device=dev)
    loss,miss=target(z,y,new)
    assert miss.tolist()==[False,True,True,False]
    g=torch.autograd.grad(loss,z)[0]
    assert torch.count_nonzero(g[[0,3]])==0
    assert g[1,2]==-.5 and -.01<g[2,2]<0. and g[1,1]==.5
    loss,_=target(z[[0,3]],y[[0,3]],new)
    assert torch.count_nonzero(torch.autograd.grad(loss,z)[0])==0
    rng=np.random.default_rng(155285)
    cfg=json.loads((root/"lock.json").read_text())["solver"]
    count=0
    for n in range(2,7):
        for j in range(5):
            g=rng.normal(size=(8,n,3))
            g[:,:,0]=0.
            g[:2,0,1]=1.
            if j<2:
                g[5:7-j]=0.
            g[7]=(g[5]+g[6])*.5
            mask=rng.uniform(size=(n,3))>.2
            mask[:,0]=mask[0,1]=True
            all_x=list(itertools.product(*(np.flatnonzero(m) for m in mask)))
            yy=[values(g,c) for c in all_x]
            idx=max((i for i,v in enumerate(yy) if min(v[:2])>0.),key=lambda i:utility(yy[i]))
            ref=np.array(all_x[idx])
            for name in ("repair","split_repair","full_new"):
                floors=limits(name,yy[idx])
                take,proof=allocate(g,mask,ref,floors,cfg)
                def ok(v):
                    return all(v[k]>=b for k,b in floors.items())
                best=max(utility(v) for v in yy if ok(v))
                got=values(g,take)
                assert ok(got) and proof["lower"]<=best+1.e-8 and best<=proof["upper"]+1.e-8
                assert abs(utility(got)-proof["lower"])<1.e-8
                count+=1
    r=dict(repairL=2.,repairR=-1.,new=1.)
    t=dict(repairL=1.,repairR=0.,new=.2)
    assert admissible("repair",t,r) and not admissible("split_repair",t,r)
    assert not admissible("full_new",t,r)
    print("passed",dev,count,"supplementary checks and gradient signs",flush=True)


if __name__=="__main__":
    check()
