"""Independent checks of the envelope, tangent cuts and the small dual solver."""
import math
import numpy as np
from scipy.optimize import minimize
import torch
from project import (Budget, project, envelope, halfspace, new_cut, values, violation, breakdown)

device = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(93810)
torch.manual_seed(9413)

# Independent positive/negative split formulation of the constrained projection.
diff = []
for n in (4,9,15):
    for rep in range(16):
        y = rng.normal(size=n)
        y /= np.linalg.norm(y)
        cap = .15+rng.random(n)
        rows = [halfspace(rng.normal(size=n),.15*rng.random(n),rep%3*.05) for _ in range(3)]
        row = new_cut(.4, y, y)
        rows.append(row)
        x, info = project(y, cap, rows)
        a,b,h = (np.array(t) for t in zip(*rows))
        # Independent solve using auxiliary coordinates v>=|x|.
        g = np.vstack([np.hstack([a,b]),np.hstack([np.eye(n),-np.eye(n)]),
                       np.hstack([-np.eye(n),-np.eye(n)])])
        k = np.r_[h,np.zeros(2*n)]
        opt = minimize(lambda u:.5*np.sum((u[:n]-y)**2), np.zeros(2*n),
                       jac=lambda u:np.r_[u[:n]-y,np.zeros(n)],
                       bounds=list(zip(-cap,cap))+[(0,None)]*n,
                       constraints={"type":"ineq","fun":lambda u:k-g@u,"jac":lambda u:-g},
                       method="SLSQP", options=dict(ftol=1e-12,maxiter=400))
        assert opt.success and info["error"]<5.e-6
        assert info["dual"]<=opt.fun+1.e-7
        diff.append(float(np.linalg.norm(x-opt.x[:n])))
assert max(diff)<2.e-5

ps = [torch.randn(*shape,device=device,dtype=torch.float64) for shape in
      ((9,7),(4,3,3,3),(5,11),(3,1))]
d = torch.cat([p.flatten() for p in ps])
d[:14] = 0.
g = torch.randn_like(d)
for right in (True,False):
    pr = Budget(ps,d,10,right,g,g,g)
    ax = pr.axes
    cap = pr.length.cpu().numpy()
    for _ in range(24):
        grad = torch.randn_like(d)
        a,b,_ = envelope(ax,grad,10)
        # Test the unnormalized analytic bound directly, including zero-mass planes.
        e,o = ax.components(grad)
        s = ax.scale.masked_fill(ax.scale==0,1.)
        b0 = ((-e).clamp_min(0)*math.sin(math.pi/36)+o.abs()*(1-math.cos(math.pi/36)))/s
        scale = float((o.abs()/s+b0).norm())
        v = cap*rng.uniform(-1,1,len(cap))
        u = torch.as_tensor(v,device=device)
        delta = ax.change(u)
        assert float(grad@delta)<=scale*(a@v+b@np.abs(v))+1.e-10
        assert abs(float(delta.norm()-u.norm()))<1.e-10
        direction = torch.randn_like(u)*(ax.scale>0)
        fd = (ax.change(u+1.e-6*direction)-ax.change(u-1.e-6*direction))/2.e-6
        assert abs(float(grad@fd-ax.tangent(grad,u)@direction))<1.e-7
        for param,orig,step in zip(ps,d.split(ax.sizes),delta.split(ax.sizes)):
            sv = lambda w:torch.linalg.svdvals(w.reshape(len(param),-1))
            assert torch.allclose(sv(orig),sv(orig+step),atol=1e-10,rtol=1e-10)
base = torch.tensor([[2.,1.,0.],[0.,1.,2.],[0.,0.,-1.],[0.,1.,1.]],device=device)
labels = torch.tensor([0,2,0,0],device=device)
v = torch.tensor([[2.,1.,1.9],[1.,2.,1.],[1.,2.,0.],[2.,1.,1.]],device=device)
m0,c0,_ = values(base,labels)
m,c,_ = values(v,labels)
facts = breakdown(m,c,m0,c0,.5)
assert facts["lost"]==2 and facts["tie"]==1 and facts["bad"]==3 and facts["won"]==1
assert torch.allclose(violation(m,m0,c0,.5),torch.tensor([.4,1.5,1.,0.],device=device))
print("verified",device,len(diff),"convex projections, max mismatch",max(diff),
      "and 48 envelope, direction, spectrum checks with tie transitions")
