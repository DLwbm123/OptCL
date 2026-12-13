"""Retrospective geometric ceiling, deliberately uses future target, not a forecast."""
import numpy as np
from analyze import load,save


def ceiling(g,k):
    idx=np.array(k)
    block=g[np.ix_(idx,idx)]
    n=np.sqrt(np.diag(block)).clip(min=1e-30)
    b=g[idx,-1]/n/np.sqrt(g[-1,-1])
    r=block/np.outer(n,n)
    q=b@np.linalg.pinv(r,rcond=1e-12,hermitian=True)@b
    assert -1e-7<=q<=1+1e-7
    q=np.clip(q,0,1)
    return float(np.sqrt(1-q)),float(np.sqrt(q))


def run():
    rows=[]
    for tag,g in load()[-1]:
        for label,idx in {"D":[0],"DC":[0,1],"DMV":[0,2,3],"DCMV":[0,1,2,3]}.items():
            e,c=ceiling(g,idx)
            rows.append(dict(**tag,model=label,best_error=e,best_cosine=c))
    save("bounds",rows)


if __name__=="__main__":
    run()
