"""Derivative, shared-offset invariance, descent, majorization and limiting cases."""
import json
from pathlib import Path
import torch
from relative import radii,distance,solve,inner,center,right,Operator
from geometry import Metric


def check(kind,shape):
    m,c,k=shape
    torch.manual_seed(3471+m)
    h=torch.randn(3,c,2*c,dtype=kind)
    h=h@h.transpose(1,2)
    h/=torch.diagonal(h,dim1=-2,dim2=-1).sum(-1)[:,None,None]
    w0=torch.randn(3,m,c*k,dtype=kind)
    w=(w0+.1*torch.randn_like(w0)).requires_grad_()
    g=torch.randn_like(w)
    r0,_=radii(w0,h,1e-12)
    f,n,scale=distance(w,h,r0,1e-12)
    auto,=torch.autograd.grad(f.sum(),w)
    normal_error=float((auto-n).abs().max().detach())
    with torch.no_grad():
        metric=Metric("cpu",kind)
        u,(_,dot,work,_)=solve(g,n,metric)
        shift=torch.randn_like(w[:,:1,:])
        after=distance(w+shift,h,r0,1e-12)
        shared_error=float((after[0]-f).abs().max())
        d=.3*torch.randn_like(w)
        diff=distance(w+d,h,r0,1e-12)[0]-f
        q=.5*inner(center(d),right(center(d),h))
        assert (diff-inner(n,d)-q).max()<1.e-5
        assert float(dot.min())>=-1e-5 and float(work.min())>=-1.e-6
        assert normal_error<1.e-5 and shared_error<1.e-5
        assert solve(g*0,n,metric)[0].abs().max()==0
        assert solve(g,-g,metric)[0].abs().max()==0
        return dict(precision=str(kind),shape=shape,gradient=normal_error,common=shared_error,
                    min_work=float(work.min()),min_residual=float(dot.min()))


def tiny():
    torch.manual_seed(1253)
    model=torch.nn.Sequential(torch.nn.Linear(8,5),torch.nn.Linear(5,4))
    params=[p for p in model.parameters() if p.ndim==2]
    memory={p:torch.eye(p.shape[1])/p.shape[1] for p in params}
    op=Operator(model,1,dict(rate=.1,target=.0002,floor=1e-12),memory)
    for i in range(4):
        for p in model.parameters():
            p.grad=torch.randn_like(p)
        op.step(.1)
    records=op.endpoints(params)
    assert all(z["distance"]<=z["quadratic"]+z["roundoff"]+1.e-7 for z in records)
    return records


if __name__=="__main__":
    z=dict(domains=[check(t,shape) for t in (torch.float64,torch.float32)
                    for shape in [(32,3,9),(5,16,1),(16,32,9),(8,3,1)]],steps=tiny())
    Path("checks.json").write_text(json.dumps(z,indent=2)+"\n")
    print(len(z["domains"]),max(q["gradient"] for q in z["domains"]))
