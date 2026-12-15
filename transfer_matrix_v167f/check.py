"""Verify row separation and invariance to an input-dependent common shift."""
from split_rule import setup,base,contrast_step,remove_row
from signed import displacement,mode
from plane import factors
from matrix import norm,tr,dot,sq
import torch

if __name__=="__main__":
    setup()
    torch.manual_seed(16761)
    spec = dict(device="cuda",dtype=torch.float64)
    x,g,w = [torch.randn(10,64,**spec) for _ in range(3)]
    d = torch.randn(10,8,**spec)
    u = mode(10,g)
    v,c = [torch.linalg.qr(torch.randn(64,8,**spec))[0] for _ in range(2)]
    system = (c,*factors(v,c,1))
    z,r,_ = contrast_step(g,x,v,d,u,1,.35,1,system)
    a = torch.randn(1,64,**spec)
    y = displacement(g,x,w,u,a,1/64)
    s,_,_ = contrast_step(g,x+u@a,v,d-u@(a@v),u,1,.35,1,system)
    leak = norm(u.T@z)
    response = norm(z@c)
    angle = dot(z,y).abs()
    err = dot(g,z+y).abs()
    assert norm(z)>0 and norm(y)>0
    assert max(leak,response,angle,err,norm(s-z))<1e-10
    assert sq(r+z@v)+sq(z)<=sq(r)+1e-10
    assert norm(remove_row(z+y,u,1)-z)<1e-10
    info = dict(gate="pass",row=leak.item(),response=response.item(),inner=angle.item(),slope=err.item(),shift=norm(s-z).item())
    base.write("check.json",info)
    print(info)
