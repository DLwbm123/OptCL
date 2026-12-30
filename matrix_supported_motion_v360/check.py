"""Small synthetic checks against a dense SVD. Use a single visible training device."""
import sys
import json
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_supported_motion_v360.optimizer import supported


@torch.no_grad()
def main():
    torch.cuda.set_per_process_memory_fraction(.1,0)
    torch.backends.cuda.matmul.allow_tf32=False
    rng=torch.Generator(device='cuda').manual_seed(271)
    err=0.
    for m,n,r,t in [(7,10,5,.2),(32,21,16,1.),(18,45,12,0.),(1,8,7,.3),(8,13,12,0.)]:
        d=torch.randn((m,n),generator=rng,device="cuda",dtype=torch.float64)
        b=torch.randn((r,n),generator=rng,device="cuda",dtype=torch.float64)
        if m==8:
            b.zero_()
        h=b.T@b
        e,V=torch.linalg.eigh(h)
        e=e.clamp_min(0)
        gain=torch.where(e>1.e-12*e.max(),(e/(e+t).clamp_min(1.e-40)).sqrt(),0.)
        z=d@(V*gain)@V.T
        u,s,vh=torch.linalg.svd(z,full_matrices=False)
        k=min(8,max(1,min(m,n)//4))
        vals=(s[:k]/d.norm()).square()
        for control in (False,True):
            a,c,info=supported(d,b,t,8,control)
            if control:
                u,_,vh=torch.linalg.svd(d,full_matrices=False)
            for x,y in [(a,u[:,:k]),(c,vh[:k].T)]:
                err=max(err,float((x@x.T-(y*vals)@y.T).abs().max()))
            assert info["supported_mass"]<=info["raw_mass"]+1.e-8
        a,c,_=supported(d*0,b,t,8)
        assert float(a.norm()+c.norm())==0.
    assert err<1.e-8
    print(json.dumps(dict(max_dense_error=err),allow_nan=False))


if __name__=="__main__":
    main()
