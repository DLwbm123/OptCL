"""Projection identity, signed regression, and constant input-gradient mode tests."""
from signed import observations, displacement, direction, mode, base, setup
from matrix import tr, norm, sq, dot
import torch

if __name__=="__main__":
    setup()
    torch.manual_seed(17030)
    spec = dict(device="cuda",dtype=torch.float64)
    loss = torch.randn(48,10,**spec)
    loss -= loss.mean(-1,keepdim=True)
    u = mode(10,loss)
    h = torch.randn(1,32,**spec)
    g,b = loss.T@h.expand(48,-1),loss.sum(0)
    a,e,weak = observations(g,b)
    rec = norm(a/e-h).item()
    assert rec<1e-10 and weak.item()<1e-20
    p = direction(torch.randn_like(h))
    q = direction(h)
    d = direction(p-q)
    assert abs(dot(d,p).item()+dot(d,q).item())<1e-10 and dot(d,p)>0
    H = torch.randn(20,32,**spec)
    w = torch.randn_like(g)
    g.add_(torch.randn_like(g)*.01)
    z = displacement(g,-.1*g,w,u,d,1./64)
    r = d-u.T@(w-.1*g)
    assert norm(r-tr(u)@z)<norm(r)
    slope = dot(g,z).abs().item()
    y = z@H.T
    row = (y-y.mean(0)).abs().max().item()
    assert norm(z)>0 and max(slope,row)<1e-10
    assert observations(torch.ones_like(g),b)[2].item()>.01
    assert norm(direction(h*0))==0
    result = dict(gate="pass",common_input_error=rec,gradient_error=slope,contrast_error=row)
    base.write("check.json",result)
    print(result)
