"""Verify invariance to rotations of a hidden weak direction and a history veto."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"transfer_matrix_v166"))
from engine import setup, base, cfg
from modes import Detector
from matrix import tr, norm, dot


@torch.no_grad()
def verify():
    torch.manual_seed(2027)
    w = torch.randn(3, 32, 48, device="cuda")
    z = torch.linalg.qr(torch.randn(3,32,32,device="cuda"))[0]
    q = z[:,:,0:1]
    u = z[:,:,2:10].clone()
    u[1,:,0] = q[1,:,0]
    y = z[:,:,10:18]
    d = Detector(cfg)
    for _ in range(cfg["window"]):
        g = torch.randn_like(w)
        g -= q@(tr(q)@g)
        g[2].zero_()
        d.observe(0, g, (u,y))
        d.count += 1
    assert d.blocks[0]["chosen"] == [True, False, False]
    b = -.05*g
    x = d.adjust(0,g,w,b,(u,y))
    before, after = norm(tr(q)@(w+b)), norm(tr(q)@(w+x))
    assert after[0] < before[0] and (x[1:] == b[1:]).all()
    err = dot(g,x-b).abs().max()
    hist = norm(tr(y)@(x-b)).max()
    assert err < 1e-5 and hist < 1e-6
    base.write("check.json",dict(mask=d.blocks[0]["chosen"],error=err.item(),action=hist.item(),
                                 before=before[0].item(),after=after[0].item()))


if __name__ == "__main__":
    setup()
    verify()
    print("ok")
