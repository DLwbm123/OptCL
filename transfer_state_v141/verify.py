"""Tests of forecast geometry without requiring the training stack."""
from analysis_core import effects,distances,ridge,predict
import numpy as np

rng=np.random.default_rng(2641)
truth=np.array([.8,-.1,1.5,.045])
samples=[]
for i in range(9):
    x=rng.normal(size=(4,48))
    y=truth@x
    z=np.vstack([x,y])
    samples.append((dict(order=i//3,i=i,lag="end"),z@z.T))
    d=distances(z@z.T,truth)
    assert d["error"]<1e-7 and abs(d["cosine"]-1)<1e-8
fit=predict(samples,1.e-4)
assert max(r["error"] for r in fit if r["model"]=="DCMV")<.001
# Alter the targets of the entire holdout fold. Its fitted weights cannot move.
changed=[]
for tag,g in samples:
    h=g.copy()
    if tag["order"]==2:
        h[-1]*=3
        h[:,-1]*=3
    changed.append((tag,h))
second=predict(changed,1.e-4)
for a,b in zip(fit,second):
    if a["order"]==2:
        assert all(a["weight_"+k]==b["weight_"+k] for k in "DCMV")
for scale in [1.,.001,100.]:
    a,b,c,r=rng.normal(size=(4,32))*scale
    for eps in (0.,.3):
        z=np.stack([a,b,c,a+b,a+c,b+c,a+b+c+eps*r])
        e=effects(z@z.T)
        assert abs(e["nonlinear"]-eps*np.linalg.norm(r)/np.linalg.norm(z[-1]))<5e-8
        assert abs(e["retain_moments"]-np.linalg.norm(z[-1]-a)/np.linalg.norm(z[-1]))<5e-8
        assert abs(sum(e["projection_"+k] for k in "Wmv")-1)<1e-9
print("forecast, fold separation and factorial checks passed")
