from pathlib import Path
import sys
import runpy
from itertools import product
import json
import numpy as np

root=Path(__file__).resolve().parent
prev=root.parent/"transfer_recovery_v158b"
sys.path[:0]=[str(prev),str(root.parent/"transfer_exchange_v158")]
from integer import refine
from allocation import allocate,utility,values


def check():
    runpy.run_path(str(prev/"check.py"),run_name="__main__")
    config=json.loads((root/"lock.json").read_text())["solver"]
    rng=np.random.default_rng(17301)
    improved=attempts=0
    for i in range(64):
        n=3+i%4
        g=rng.normal(size=(8,n,3))
        g[:,:,0]=0.
        g[:2,0,1]=1.
        allowed=rng.random((n,3))>.2
        allowed[:,0]=True
        allowed[0,1]=True
        options=list(product(*(np.flatnonzero(v) for v in allowed)))
        y=[values(g,x) for x in options]
        candidates=[j for j,v in enumerate(y) if min(v[:2])>0.]
        k=rng.choice(candidates)
        ref=np.array(options[k])
        floors={0:y[k][0],1:0.}
        if i%3:
            floors[7]=y[k][7]
        def feasible(v):
            return all(v[a]>=b for a,b in floors.items())
        opt=max(utility(v) for v in y if feasible(v))
        old,p=allocate(g,allowed,ref,floors,config)
        new,q=allocate(g,allowed,ref,floors,config,[old],refine=refine)
        v=values(g,new)
        assert feasible(v) and allowed[np.arange(n),new].all()
        assert p["lower"]<=utility(v)+1.e-10 and abs(utility(v)-q["lower"])<1.e-9
        assert utility(v)<=opt+1.e-8 and opt<=q["upper"]+1.e-8
        assert abs(p["upper"]-q["upper"])<1.e-8
        attempts+=bool(q["attempts"])
        improved+=q["lower"]>p["lower"]+1.e-8
    assert improved>0
    print("passed",64,"integer bounds",attempts,"reopened",improved,"strictly improved",flush=True)


if __name__=="__main__":
    check()
