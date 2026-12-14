import torch
from runner import setup,base,cfg,study
from allocation import mixture,pressure
from rule import spread
from matrix import norm,tr,dot

if __name__ == "__main__":
    setup()
    torch.manual_seed(10765)
    g = torch.randn(2,8,64,device="cuda")
    b = study.high(g,base.RATE)[0]
    s,_ = spread(g,b,cfg["rho"])
    v = torch.linalg.qr(tr(b))[0]
    w = torch.linalg.qr(tr(b),mode="complete")[0][:,:,8:16]
    a = pressure(b,v)
    z = pressure(b,w)
    assert (a-8).abs().max()<1e-4 and z.max()<1e-6
    p = a.clamp_min(1)
    m = mixture(b,s,p/(1+p))
    err = (dot(g,m-b)/dot(g,b)).abs().max().item()
    opt = norm((m-b)+p*(m-s)).max().item()
    rot = torch.linalg.qr(torch.randn(64,64,device="cuda"))[0]
    eq = (a-pressure(b@rot,tr(rot)@v)).abs().max().item()
    assert max(err,opt,eq)<1e-4
    base.write("check.json",dict(progress=err,stationarity=opt,rotation=eq,
                                 aligned=a.mean().item(),perpendicular=z.max().item()))
    print("ok")
