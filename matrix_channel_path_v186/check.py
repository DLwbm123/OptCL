"""Verify the channel path against explicit Kronecker factors."""
import json
import torch
from channel_path import path_step, response_change
from risk import constrained, exit_statistics
from lifetime import factor
from geometry import Metric


def check():
    torch.manual_seed(18520)
    metric = Metric("cpu",torch.float32)
    cases = []
    for m,c,k in ((64,3,9),(18,32,9),(32,8,1),(20,64,1)):
        a = torch.randn(c,c)
        h = a@a.T
        h /= h.trace()
        b,_ = factor(h,1,.03)
        H = torch.kron(h,torch.eye(k))
        B = torch.kron(b,torch.eye(k))
        w0 = torch.randn(m,c*k)
        e = torch.randn_like(w0)
        w = w0+torch.randn_like(e)
        g = torch.randn(1,m,c*k)
        step,_,_,err = path_step(g,w[None],w0[None],b[None],(h@b)[None],(e@B)[None],metric)
        exact,_ = constrained(g,w[None],w0[None],B[None],(H@B)[None],(e@B)[None],metric)
        delta = float((step-exact).norm()/exact.norm())
        assert err.amin() >= -1e-5 and delta < 1.e-5 and (step*g).sum()>0
        local, cross, drift = response_change(w,w0,h,e)
        s,t,u = exit_statistics(w,w0,H,e)
        assert abs(local-s)+abs(cross-t)<1e-6 and float((drift-u).norm())<1.e-5
        cases.append(dict(out=m,channels=c,positions=k,step_error=delta,change_error=abs(local-s)))
    return cases


if __name__=="__main__":
    print(json.dumps(check(), indent=2))
