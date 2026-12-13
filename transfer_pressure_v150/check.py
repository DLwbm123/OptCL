from itertools import product
import numpy as np
import torch
from torch.nn import functional as F
from budget import Budget, interference, solve

rng = np.random.default_rng(41037)
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(3503)
tests = []
for n in (3,5,7):
    choices = np.array(list(product(range(3),repeat=n)))
    row = np.arange(n)
    for _ in range(32):
        h, c = [rng.standard_normal((n,3)) for _ in range(2)]
        permitted = rng.random((n,3))>.2
        h[:,0] = c[:,0] = 0.
        permitted[:,0] = True
        ix, s = solve(h,c,permitted,"budget")
        valid = permitted[row,choices].all(1) & (c[row,choices].sum(1)<=0)
        optimum = h[row,choices[valid]].sum(1).min()
        assert s["dual"] <= optimum+1.e-10 and optimum <= s["objective"]+1.e-10
        assert permitted[row,ix].all() and c[row,ix].sum() <= 0
        tests.append(s["objective"]-optimum)

z = torch.randn(60,20,device=device,dtype=torch.float64,requires_grad=True)
y = torch.randint(10,20,(60,),device=device)
old = torch.arange(10,device=device)
ce = F.cross_entropy(z,y) - F.cross_entropy(z[:,10:],y-10)
resid = ce - interference(z,old).mean()
assert abs(float(resid.detach()))<1.e-12
assert torch.autograd.grad(resid,z)[0].abs().max()<1.e-12
params = [torch.randn(17,19,device=device), torch.randn(6,5,3,3,device=device)]
d = torch.cat([p.flatten() for p in params]).double()
for right in (True, False):
    a,g,b = (torch.randn_like(d) for _ in range(3))
    alg = Budget(params,d,10,right,a,g,b)
    for mode,kappa in (("raw",0.),("local",0.),("budget",0.),("budget",.05)):
        x, s = alg.choose(mode,kappa)
        delta = alg.axes.change(x)
        assert float(g@delta)<1.e-10
        assert abs(float(a@delta)-s["objective"])<1.e-10
        assert abs(float(b@delta+kappa*(delta@delta))-s["budget"])<1.e-10
        assert abs(float(delta@delta)-s["energy"])<1.e-10
print("verified",len(tests),"discrete optima against primal and dual bounds, group loss and chord costs",device)
