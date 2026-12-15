"""Convex-hull projection optimality, exchange invariance, and degenerate cases."""
from agreement import min_norm, setup, base, displacement
from signed import mode
from matrix import tr, norm, sq, dot
import torch

if __name__=="__main__":
    setup()
    torch.manual_seed(16780)
    spec = dict(device="cuda",dtype=torch.float64)
    a = torch.randn(10,1,32,**spec)
    b = torch.randn_like(a)
    b[0] = -a[0]
    b[1] = 2*a[1]
    b[2] = a[2]
    a[3].zero_()
    d,t = min_norm(a,b)
    v,_ = min_norm(b,a)
    eps = (torch.minimum(dot(d,a),dot(d,b))-sq(d)).abs().max()
    symmetry = norm(d-v).max()
    assert max(eps,symmetry)<1e-10 and t.min()>=0 and t.max()<=1
    assert norm(d[[0,3]]).max()<1e-10 and norm(d[1:3]-a[1:3]).max()<1e-10
    w = torch.randn(10,32,**spec)
    g = torch.randn_like(w)
    z = displacement(g,-.1*g,w,mode(10,w),d[5],1./64)
    err = dot(g,z).abs()
    assert err<1e-10 and norm(z-z.mean(0))<1e-10
    info = dict(gate="pass",dual_error=eps.item(),exchange=symmetry.item(),gradient=err.item())
    base.write("check.json",info)
    print(info)
