"""Exercise the actual controller with artificial nonlinear and linear responses."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import lsq_linear
from control import solve, pack, remember, intervene, write

cfg = json.loads(Path("lock.json").read_text())
rng = np.random.default_rng(130)
for k in range(1,8):
    for trial in range(12):
        x = rng.normal(size=(20,k))
        if trial%3==0:
            x[:,0] = 0.
        y = rng.normal(size=20)
        a,err = solve(x,y,cfg["penalty"])
        design = np.vstack([x,np.eye(k)[1:]*np.sqrt(cfg["penalty"])])
        target = np.r_[-y,np.zeros(k-1)]
        b = lsq_linear(design,target,bounds=(np.r_[0.,np.full(k-1,-.5)],
                       np.r_[1.,np.full(k-1,.5)]),tol=1e-12).x
        assert abs(np.linalg.norm(design@a-target)-np.linalg.norm(design@b-target))<1e-7

torch.manual_seed(130)
for nonlinear in [False,True]:
    s,c = (torch.nn.Parameter(torch.randn(5)) for _ in range(2))
    x = torch.randn(4,18,5)
    y = torch.randn_like(x)
    def obs(i):
        z = x[i]@s+y[i]@c
        return z.tanh() if nonlinear else z
    params = (s,c)
    base = pack(params)
    hist = remember(params,obs,4)
    write(params,base+torch.randn(10))
    actual = pack(params)
    points,log = intervene((s,),(c,),base,hist,obs,cfg)
    assert torch.equal(actual,points["base"]) and torch.equal(actual,pack(params))
    for name,row in log["actions"].items():
        if not nonlinear:
            assert abs(row["cost"]-row["proxy"]) < 5e-5
        if name!="matched":
            assert row["cost"]<=log["actions"]["base"]["cost"]+1e-6
    if not nonlinear:
        assert log["actions"]["joint"]["cost"]<=log["actions"]["protected"]["cost"]+1e-6
print("84 bounded solves, linear and nonlinear paired writes verified")
