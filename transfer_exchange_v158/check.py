from pathlib import Path
from itertools import product
import sys
import json

import numpy as np
import torch
from allocation import allocate,utility,values
from geometry import exact_plane_gains

base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/"transfer_consensus_v157"))
from calibrate import PlaneCosts,total

cfg=json.loads((base/"lock.json").read_text())["solver"]


def small():
    rng=np.random.default_rng(1842)
    checks=0
    for n in range(2,7):
        for _ in range(6):
            g=rng.normal(size=(7,n,3))
            g[:,:,0]=0.
            g[:2,0,1]=1.
            mask=rng.random(size=(n,3))>.23
            mask[:,0]=mask[0,1]=True
            options=list(product(*(np.flatnonzero(a) for a in mask)))
            gains=[values(g,c) for c in options]
            i=max((i for i,v in enumerate(gains) if min(v[:2])>0.),key=lambda i:utility(gains[i]))
            ref=np.array(options[i])
            for local,held in [(False,[]),(False,[0]),(True,[0]),(False,[0,2]),(False,[0,5,6])]:
                allow=mask.copy()
                floors={0:0.,1:0.,**{k:gains[i][k] for k in held}}
                row=np.arange(n)
                if local:
                    allow &= g[0]>=g[0,row,ref,None]
                def valid(j):
                    return allow[row,options[j]].all() and all(gains[j][k]>=v for k,v in floors.items())
                best=max(utility(v) for j,v in enumerate(gains) if valid(j))
                action,proof=allocate(g,allow,ref,floors,cfg)
                assert valid(options.index(tuple(action))) and not proof["overflow"]
                assert abs(utility(values(g,action))-proof["lower"])<1.e-10
                assert proof["lower"]<=best+1.e-8 and best<=proof["upper"]+1.e-8
                checks+=1
    return checks


def example():
    g=np.zeros((7,2,3))
    g[0,:,1:]=[[.4,.2],[.4,.6]]
    g[1,:,1:]=[[.5,.5],[.5,.4]]
    g[4,0,1]=-.5
    ref=np.ones(2,dtype=int)
    floors={0:.8,1:0.}
    local,_=allocate(g,g[0]>=.4,ref,floors,cfg)
    exchange,_=allocate(g,np.ones((2,3),bool),ref,floors,cfg,warm=[local])
    assert list(exchange)==[2,2] and utility(values(g,exchange))>utility(values(g,local))


def geometry(dev):
    torch.manual_seed(4401)
    rng=np.random.default_rng(7739)
    params=[torch.randn(s,device=dev) for s in ((7,5),(6,3,2,2))]
    w=torch.cat([x.flatten() for x in params])
    d=torch.randn_like(w)
    signals={k:torch.randn_like(w) for k in ("teacher","new","crossL","crossR")}
    for right in (False,True):
        costs=PlaneCosts(params,d,signals,torch.randn_like(d),right,10.)
        gains=exact_plane_gains(costs,w,signals)
        for _ in range(5):
            ix=rng.integers(3,size=len(costs.allowed))
            step=w+costs.axes.change(costs.chord(ix)).float()-w
            for k,v in signals.items():
                target=-v.double().dot(step.double()).item()
                assert abs(total(gains[k],ix)-target)<1.e-9
            j=0
            for p in params:
                sl=slice(j,j+p.numel())
                def spectrum(vec):
                    return torch.linalg.svdvals(vec[sl].double().reshape(len(p),-1))
                torch.testing.assert_close(spectrum(d+step),spectrum(d),atol=2.e-6,rtol=1.e-6)
                j+=p.numel()


if __name__=="__main__":
    dev="cuda" if torch.cuda.is_available() else "cpu"
    count=small()
    example()
    geometry(dev)
    print("passed",dev,count,"exhaustive checks, exchange example and FP32 writeback",flush=True)
