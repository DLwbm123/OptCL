"""Disjoint two-sample obstructions. No biased classifier is fitted."""
from collections import defaultdict
import math
import numpy as np


def match(a,b):
    """Largest set of disjoint conflicts on one unordered pair of groups."""
    a=sorted(a,reverse=True)
    b=sorted(b)
    i=0
    diffs=[]
    for v in b:
        if i==len(a):
            break
        if a[i]+v>1.e-12:
            diffs.append(float(a[i]+v))
            i+=1
    return diffs


def audit(z,y):
    n,k=z.shape
    assert k%10==0 and k>10 and y.shape==(n,)
    assert np.isfinite(z).all()
    z=z.astype(np.float64)
    group=y//10
    scores=z.reshape(n,k//10,10)
    matrix=scores.max(2)
    idx=np.arange(n)
    local=scores[idx,group].argmax(1)==y%10
    true=matrix[idx,group]
    alt=matrix.copy()
    alt[idx,group]=-np.inf
    rival=alt.argmax(1)
    need=alt[idx,rival]-true
    won=z.argmax(1)==y
    assert not (won & ~local).any()
    gap=int((local & ~won).sum())
    p=defaultdict(list)
    for i in np.flatnonzero(local):
        p[group[i],rival[i]].append(float(need[i]))
    rows=[]
    margins=[]
    for a in range(k//10):
        for b in range(a+1,k//10):
            m=match(p[a,b],p[b,a])
            rows.append(dict(i=a,j=b,forward=len(p[a,b]),reverse=len(p[b,a]),
                             conflicts=len(m),total_slack=sum(m)))
            margins+=m
    bad=len(margins)
    assert bad<=gap and sum(x["forward"]+x["reverse"] for x in rows)==int(local.sum())
    # Relative lower bound on l2 norm needed for nonconstant group offsets
    # to recover at least half of the room between conditional and joint accuracy.
    h=max(0,bad-(gap//2))
    bound=math.sqrt(sum(a*a for a in sorted(margins)[:h]))/2
    scale=np.linalg.norm(matrix-matrix.mean(1,keepdims=True))
    return dict(n=n,local=int(local.sum()),correct=int(won.sum()),gap=gap,
                obstruction=bad,upper=int(local.sum())-bad,
                fraction=bad/gap if gap else 0.,pairs=rows,
                norm_lower=bound,scale=float(scale),rel_lower=bound/scale if scale else None)
