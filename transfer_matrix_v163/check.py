"""Algebra gate on the assigned device. No training data or label access."""
import json
from pathlib import Path
import torch
import matrix as op


def main():
    cfg = json.loads(Path("lock.json").read_text())
    assert cfg["frozen"]
    torch.manual_seed(421100)
    torch.backends.cuda.matmul.allow_tf32=False
    print("running",torch.__version__,torch.cuda.get_device_name(),flush=True)
    result = {"device": torch.cuda.get_device_name(),"torch": str(torch.__version__)}
    for dtype in (torch.float64,torch.float32):
        poly=op.Polynomial("cuda",dtype)
        summary={}
        def upper(k,x):
            assert torch.isfinite(x).all(), k
            summary[k] = max(summary.get(k,0.), x.max().item())
        for m,n in [(8,17),(16,16),(32,95),(64,147),(96,112)]:
            rng=lambda i,j:torch.randn(16,i,j,device="cuda",dtype=dtype)
            g=rng(m,n)
            g[0]=0
            g[1]=g[1,:1].expand_as(g[1]).clone()
            g[2]=torch.eye(m,n,device="cuda",dtype=dtype)
            b,h,L=poly(g,.1)
            ref=op.exact(g,.1)
            rel=op.norm(ref-b)/op.norm(ref).clamp_min(1e-22)
            upper("relative_max",rel)
            bound=1/torch.cosh(8*torch.acosh(1+8/(27*L)))
            upper("excess",rel-bound)
            # Independent interpolant using eigenvalues on the same interval.
            l,s,r=torch.linalg.svd(g,full_matrices=False)
            lam=s.square()*m/s.square().sum(-1,keepdim=True).clamp_min(1e-24)
            theta=torch.acos((1-2*lam/L.squeeze(-1)).clamp(-1,1))
            coef=op.root(L*poly.nodes)@poly.map
            vals=(coef*torch.cos(theta[...,None]*torch.arange(8,device="cuda"))).sum(-1)
            via=(l*(-.1*s*vals).unsqueeze(-2))@r
            upper("recurrence",op.norm(b-via)/op.norm(ref).clamp_min(1e-22))
            q=rng(m,m)
            a=q@op.tr(q)/m
            old=rng(m,n)*.01
            for rank in [1,4]:
                u=torch.linalg.qr(rng(m,rank)).Q
                state=op.state(u,a@u,op.tr(u)@old)
                for branch in ["turn","project","reverse"]:
                    x,z=op.adjust(b,h,g,state,branch,.35,1.e-6)
                    delta=x-b
                    upper("progress",op.dot(g,delta).abs()/op.dot(g,b).abs().clamp_min(1e-18))
                    upper("radius",op.norm(delta)/op.norm(b).clamp_min(1e-18))
                    diff=op.dot(old,delta)+.5*(op.dot(x,a@x)-op.dot(b,a@b))
                    upper("model",(diff-z[...,2:3]).abs())
                    upper("drift",(state[2]+op.tr(state[1])@x-op.tr(u)@(old+a@x)).abs())
                    if branch!="reverse":
                        upper("worse",diff)
                    if branch=="turn" and rank>1:
                        upper("active",op.norm(delta))
                        upper("gram",op.norm(op.tr(x)@x-op.tr(b)@b-op.tr(delta)@delta))
        print(dtype,summary,flush=True)
        tol=1.e-9 if dtype==torch.float64 else 1.e-4
        assert all(summary[k]<tol for k in ("progress","model","drift","worse","gram","excess","recurrence"))
        assert summary["active"]>0 and summary["radius"]<.35+tol
        result[str(dtype)]=summary
    result["gate"]="pass"
    Path("results/check.json").write_text(json.dumps(result,allow_nan=False,indent=2))
    print("passed",flush=True)


if __name__=="__main__":
    main()
