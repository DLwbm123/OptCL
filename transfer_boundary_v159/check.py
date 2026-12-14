from pathlib import Path
from itertools import product
import json
import sys
import runpy
import numpy as np
import torch
from boundary import borders,objective,penalty,accept

root=Path(__file__).resolve().parent
parent=root.parent/"transfer_integer_v158c"
sys.path[:0]=[str(parent),str(root.parent/"transfer_exchange_v158"),str(root.parent/"transfer_consensus_v157")]
from direction import search,metric,score_arrays,limits
from allocation import values
from calibrate import PlaneCosts


def boundary_checks(dev):
    rng=np.random.default_rng(112)
    new=torch.tensor([0,2,4],device=dev)
    for _ in range(10):
        y=new[torch.tensor(rng.integers(0,3,32),device=dev)]
        z=torch.tensor(rng.integers(-2,3,(32,9)),device=dev,dtype=torch.float32)
        u=z+torch.tensor(rng.integers(-3,4,z.shape),device=dev,dtype=torch.float32)
        q=borders(z,y,new)
        v=borders(u,y,new)
        a,b=penalty(q,v)
        assert bool((b>=((z.argmax(1)==y)&(u.argmax(1)!=y))).all())
        assert not b[z.argmax(1)!=y].any() and not penalty(q,q)[1].any()
    z=torch.tensor([[4.,1.,2.,0.,-1.],[3.,3.,0.,-1.,2.]],device=dev)
    y=torch.zeros(2,dtype=torch.long,device=dev)
    q=borders(z,y,new)
    v=z.clone()
    v[0,3]=2.5
    v[1,3]=4.
    v.requires_grad_()
    after,loss=objective(v,y,new,q)
    assert after[2][0,1]==3 and q[2][0,1]==1
    assert abs(float(loss["boundary"][0].detach())-2./3)<1.e-9
    assert loss["boundary"][1]==1.
    g=torch.autograd.grad(loss["boundary"].sum(),v)[0]
    assert g[0,3]>0 and g[0,0]<0 and g[0,1]==0.
    assert not g[1].any()
    d=dict(correct=4,lost=1,boundary=.2)
    for patch in (dict(correct=3),dict(lost=2),dict(boundary=.21)):
        assert not accept(dict(d,**patch),d,"boundary")
    assert accept(d,d,"boundary")


def solver_checks(dev):
    cfg=json.loads((root/"lock.json").read_text())
    solver=cfg["solver"]
    rng=np.random.default_rng(978)
    torch.manual_seed(152)
    for side in (False,True):
        params=[torch.randn(5,5,device=dev),torch.randn(4,3,2,2,device=dev)]
        w=torch.cat([v.flatten() for v in params])
        v=lambda:torch.randn_like(w)
        cost=PlaneCosts(params,v(),dict(teacher=v(),new=v()),v(),side,10.)
        def model(a):
            return w+cost.axes.change(cost.chord(a)).float()
        for _ in range(3):
            parent=model(rng.integers(0,3,len(cost.allowed)))
            energy,distance=metric(cost,w,parent)
            ix=rng.integers(0,3,len(energy))
            ixrow=np.arange(len(ix))
            for raw,t in ((energy,w),(distance,parent)):
                result=(model(ix)-t).double().square().sum().item()
                assert abs(raw[ixrow,ix].sum()-result)<1.e-10
    count=0
    for i in range(36):
        n=3+i%4
        g=rng.normal(size=(8,n,3))
        g[:,:,0]=0.
        allow=rng.uniform(size=(n,3))>.22
        allow[:,0]=allow[0,1]=True
        ref=np.zeros(n,dtype=int)
        center=ref.copy()
        center[0]=1
        g[[0,1,7],0,1]=1.
        angle=rng.uniform(.02,1.,(n,1))*np.array([[0.,1.,-1.]])
        angle[0,1]=1.
        energy=angle**2
        distance=(angle-angle[np.arange(n),center][:,None])**2
        signal=rng.normal(size=(n,3))
        signal[:,0]=0.
        r=cfg["boundary"]["radii"][i%2]
        ix,b=search(g,signal,(allow,energy,distance),ref,center,r,solver)
        u,mass,scale=score_arrays(g,signal,allow,distance,energy,center)
        floors=limits(g,mass,ref,center,r)
        def ok(s):
            return all(s[k]>=lim for k,lim in floors.items())
        opt=max(s[0] for a in product(*(np.flatnonzero(v) for v in allow)) if ok(s:=values(u,a)))
        assert ok(values(u,ix)) and b["lower"]<=opt+1.e-8 and opt<=b["upper"]+1.e-8
        assert abs(b["lower"]-values(u,ix)[0])<1.e-9
        assert distance[np.arange(n),ix].sum()<=r*r*energy[np.arange(n),center].sum()+1.e-10
        count+=1
    return count


if __name__=="__main__":
    dev="cuda" if torch.cuda.is_available() else "cpu"
    boundary_checks(dev)
    count=solver_checks(dev)
    print("passed",dev,count,"bounded solves, finite margins, tie and flip tests",flush=True)
