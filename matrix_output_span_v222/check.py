"""Compare the closed form to the constrained solution in the actual spectral metric."""
from copy import deepcopy
from pathlib import Path
import json
import torch
from optimizer import Rule, MatrixOptimizer, unit, project, tr, inner, mv
from trial import Matrix, Grouped

torch.set_default_dtype(torch.float64)
torch.manual_seed(937)
err = dict(orthogonality=0., residual=0., bound=0., first=0., increase=0.,
           reflected=0., checkpoint=0., restored=0., fixed_window=0., constant=0.)
def observe(key,tensor):
    err[key] = max(err[key],float(tensor.detach().abs().amax()))


for m,n in ((3,7),(7,3),(4,4),(1,5),(5,1)):
    w = torch.randn(3,m,n)
    g = torch.randn_like(w)
    signs = lambda d:torch.sign(torch.randn(3,d))
    sl,sr = signs(m),signs(n)
    change = sl[:,:,None]*sr[:,None,:]
    hist = torch.randn(3,n)
    for mode in ("span","scalar"):
        a = Rule(w,mode,4,hist)
        mirror = Rule(w*change,mode,4,hist*sr)
        empty = Rule(w,mode,4)
        first,_ = empty.update(w,g,.1,.1,.0002)
        for k in range(8):
            b = g+.1*torch.randn_like(g) if k else g
            if k==6:
                b.zero_()
            out,z = a.update(w,b,.1,.1,.0002)
            other,_ = mirror.update(w*change,b*change,.1,.1,.0002)
            if k==0:
                observe("first",out-first)
            if k==3:
                start = a.total.clone()
            if k>=4:
                observe("fixed_window",a.total-start)
            observe("reflected",out-other*change)
            observe("residual",z[:,7])
            observe("bound",(z[:,2]-1.).clamp_min(0))
            observe("increase",inner(b,out-w).clamp_min(0))
            assert torch.isfinite(z).all()
        x = g if m<=n else tr(g).contiguous()
        A = a.metric(x)
        d = A@g if m<=n else g@A
        u,q = unit(a.total),a.axis
        p = project(d,A,u,q,mode)
        diff = d-p
        if mode=="span":
            observe("residual",mv(tr(diff),u))
        else:
            observe("residual",(mv(tr(diff),u)*q).sum(-1))
        # Orthogonality in the inverse metric, independent of the training expression.
        inv = torch.linalg.inv(A)
        observe("orthogonality",inner(p,inv@diff if m<=n else diff@inv))
        example = Rule(w,mode,4,hist)
        for _ in range(4):
            _,rho,_ = example.observe(g)
        observe("constant",rho-1.)

for mode in ("span","scalar"):
    params = [torch.nn.Parameter(torch.randn(5,3)),torch.nn.Parameter(torch.randn(5))]
    opt = MatrixOptimizer(params,window=4,mode=mode)
    for task in range(3):
        for k in range(7):
            for p in params:
                p.grad = torch.randn_like(p)
            if k in (2,6):
                clone = [torch.nn.Parameter(p.detach().clone()) for p in params]
                alt = MatrixOptimizer(clone,window=4,mode=mode)
                alt.load_state_dict(deepcopy(opt.state_dict()))
                for p,v in zip(params,clone,strict=True):
                    v.grad = p.grad.clone()
                alt.step()
            opt.step()
            if k in (2,6):
                for u,v in zip(clone,params,strict=True):
                    observe("checkpoint",u-v)
        saved = deepcopy(opt.state_dict())
        alt.load_state_dict(saved)
        opt.finish_task()
        alt.finish_task()
        observe("restored",opt.state[params[0]]["profile"]-alt.state[clone[0]]["profile"])
assert max(err.values())<1.e-8,err
Path("checks.json").write_text(json.dumps(err,indent=2)+"\n")
print(err)
