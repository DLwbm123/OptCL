from pathway import setup,base,make_columns,factors
from plane import solve_both
from matrix import sq,norm,tr,dot
import torch

if __name__=="__main__":
    setup()
    torch.manual_seed(617540)
    spec = dict(device="cuda",dtype=torch.float64)
    steps = torch.randn(32,10,60,**spec)
    l = torch.randn(10,8,**spec)
    p = torch.randn(60,8,**spec)
    y = steps.transpose(-1,-2)@l
    path = y.sum(0)
    flip = y[::2].sum(0)-y[1::2].sum(0)
    energy = ((tr(steps)@(steps@p))/sq(steps)).sum(0)
    assert norm(path-steps.sum(0).T@l)<1e-10
    assert norm(flip-path)>1
    v = torch.linalg.qr(p)[0]
    c = torch.linalg.qr(make_columns("path",energy,energy,path,flip))[0]
    g = torch.randn(10,60,**spec)
    d = torch.randn(10,8,**spec)
    x = -.1*g
    z,r,_ = solve_both(g,x,v,d,c,*factors(v,c,1),.35)
    assert norm(z)>0 and (sq(r+z@v)+sq(z)<=sq(r)+1e-10).all()
    errs = [norm(z@path)/norm(path),norm(z@energy)/norm(energy),dot(g,z).abs()]
    assert max(errs)<1e-10
    info = dict(gate="pass",path=errs[0].item(),energy=errs[1].item(),slope=errs[2].item())
    base.write("check.json",info)
    print(info)
