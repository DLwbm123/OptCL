"""GPU checks of the affine low-rank update and history transfer."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from matrix_retained_v362.optimizer import select, transfer, constrained, Retained

torch.set_num_threads(1)
torch.cuda.set_per_process_memory_fraction(.1)
torch.manual_seed(496733)
def rand(*shape):return torch.randn(*shape,device='cuda',dtype=torch.double)
def basis(n,k):return torch.linalg.qr(rand(n,k)).Q

errors=[]
for idx in range(12):
    m,n,k=7,21,5
    w,p,g=rand(m,n),rand(m,n),rand(m,n)
    v,q,u=basis(n,k),basis(n,3),basis(k,4)
    new=v@u
    t=rand(m,3)
    target=transfer(w@v,u,q,new,t-w@q,True)
    errors.append(float((target-(w+(t-w@q)@q.T)@new).abs().max()))
    a=rand(4).abs()*.1
    h=torch.eye(n,device=w.device,dtype=w.dtype)+(new*a)@new.T
    y=torch.linalg.solve(h,(p-((w@new-target)*a)@new.T).T).T
    normal=torch.linalg.solve(h,g.T).T
    exact=y-normal*((y*g).sum().clamp_min(0)/(normal*g).sum())
    x=constrained(w,p,g,new,target,a/(1.+a))
    errors.append(float((exact-x).abs().max()))
assert max(errors)<1.e-10
# A constant activity profile must not trigger directional protection.
level=rand(3,6).square()
assert not select(level,torch.diag_embed(level),False)[0].any()
for rule in ('all','select','carry'):
    param=torch.nn.Parameter(w.float().clone())
    opt=Retained([param],rule=rule,k=4,prior=0.)
    for i in range(63):
        param.grad=rand(m,n).float()
        opt.step()
    assert opt.audit()['totals']['correction_sq']>0 and len(opt.stats)==3
print(json.dumps(dict(max_dense_error=max(errors),stationary_exact=True)))
