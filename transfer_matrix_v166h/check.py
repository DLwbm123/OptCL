"""Orthogonal-complement identities, including rank deficiency and radius clipping."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"transfer_matrix_v166f"))
import runner
from paths import allocate
from matrix import dot,norm,tr


if __name__ == "__main__":
    runner.setup()
    torch.manual_seed(3411)
    g = torch.randn(6,10,80,device="cuda",dtype=torch.float64)
    v = torch.eye(80,device="cuda",dtype=g.dtype)[:,:8].expand(6,-1,-1)
    g[0].zero_()
    g[1,:,8:] = 0
    g[2,:,:8] = 0
    g[3,:,:8] *= 3
    m = -g*.1
    z,a,ok,q,goal,r = allocate(g,m,v,.5,1.)
    assert ok.flatten().tolist() == [False]*3+[True]*3
    assert (z[:3] == 0).all()
    slope = dot(g,z).abs().max()
    sym = norm(z@tr(g)-g@tr(z)).max()
    ratio = dot(a,m+z)/dot(g,m+z).clamp_max(-1e-24)
    err = (ratio-goal)[ok].abs().max()
    assert max(slope,sym,err)<1e-11
    small = allocate(g,m,v,.5,.005)[0]
    assert norm(small).max() > 0 and (norm(small) <= .005*norm(m)+1e-12).all()
    runner.base.write("check.json",dict(slope=slope.item(),symmetry=sym.item(),target=err.item(),
                                       cap_ratio=(norm(small)/norm(m).clamp_min(1e-25)).max().item()))
    print("ok")
