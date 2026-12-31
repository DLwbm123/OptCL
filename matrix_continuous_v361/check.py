"""CUDA algebra checks and a short time-stream invariance test."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from matrix_continuous_v361.optimizer import Continuous, coefficients, anchored
torch.set_num_threads(1)
torch.manual_seed(496733)
torch.cuda.set_per_process_memory_fraction(.1)
def rand(*shape):return torch.randn(*shape,device='cuda',dtype=torch.double)
errors=[]
for n,k,tail in [(5,3,.2),(32,8,0.),(64,4,3.)]:
    v=torch.linalg.qr(rand(n,k)).Q
    e=rand(k).square()*18.
    b=e.new_tensor([tail])
    for match in (True,False):
        inc,out,a,gap=coefficients(e[None,:],b,b.new_tensor([n]),.1,match)
        if match:assert float(gap.max())<1.e-10
        w,p,anchor=rand(7,n),rand(7,n),rand(7,n)
        y=anchored(w,p,dict(v=v,inc=inc[0],out=out[0],anchor=anchor))
        I=torch.eye(n,device=w.device,dtype=w.dtype)
        h=I+a[0]*((v*e)@v.T+tail*I)
        exact=anchor+torch.linalg.solve(h,(w+p-anchor).T).T-w
        errors.append(float((exact-y).abs().max()))
assert max(errors)<1.e-10
def trace(rule,observe):
    p=torch.nn.Parameter(w.float().clone())
    opt=Continuous([p],rule=rule,prior=0.,k=4)
    for i in range(47):
        p.grad=((i%5+1)*anchor+p.detach()).float()
        opt.step()
        if observe and i in (3,19,26,39,41):opt.audit()
        if rule=="boundary" and i==24:opt.reset_anchor()
    assert opt.samples==5 and opt.changes==(1 if rule=="boundary" else 2)
    assert opt.audit()['totals']['changed']>0
    return p.detach()
for r in ("low","boundary","matched"):
    assert torch.equal(trace(r,False),trace(r,True))
print(json.dumps(dict(max_dense_error=max(errors),audit_invariance=True)))
