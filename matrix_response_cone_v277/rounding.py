"""An FP32 stress case to separate solver error from rounding in a stiff metric.

This constructs synthetic single-row states. It cannot reconstruct a GPU run.
"""
from pathlib import Path
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_response_cone_v277.optimizer import cone, checks, solve, penalty, unit
from matrix_split_v230.optimizer import factors

def stress(n,amp):
    values=[]
    for _ in range(32):
        w=torch.randn(1,n)*amp
        p=unit(torch.randn_like(w))*4.45e-6*n**.5
        g=unit(torch.randn_like(w))
        left=torch.tensor([[1.]])
        right=unit(torch.randn(n,1))*.8
        r=penalty(torch.randn_like(w)*1.e-5,left,right,128.)
        cfg=factors(left,right,128.,w)
        step,u,v,ok,_=cone(p,solve(p,cfg),g,r,cfg)
        assert ok
        def assess(t):
            d,_,_,q=checks(p,g,r,t,step,u,v,left,right,128.)
            return d,q
        d,q=assess(w)
        _,z=assess(torch.zeros_like(w))
        # Independent FP64 reference with the stored factors, including their norm.
        p64,g64,r64=p.double(),g.double(),r.double()
        cfg64=factors(left.double(),right.double(),128.,p64)
        exact,_,_,ok,_=cone(p64,solve(p64,cfg64),g64,r64,cfg64)
        assert ok
        tri=z[-1]+(d-step).norm()/p.norm()
        error=(d.double()-exact).norm()/p64.norm()
        assert error<=tri+2.e-6 and error<=q[-1]+2.e-6
        values.append(torch.stack([q[-1],q[1],z[-1],tri,error]))
    return torch.stack(values).amax(0).tolist()


if __name__=="__main__":
    torch.manual_seed(19033)
    torch.set_num_threads(1)
    print("length scale post_bound outward pre_bound triangular_bound direct_error")
    for n in (192,7104):
        for amp in (0.,.01,.3):
            print(n,amp,*("%.7g"%x for x in stress(n,amp)))
