"""Audit the analytical constrained update against a dense KKT system."""
from run import base, setup
from motion import solve
from matrix import dot, norm, sq, tr
import torch


def check():
    setup()
    torch.manual_seed(16731)
    specs = dict(device="cuda",dtype=torch.float64)
    g = torch.randn(9,5,13,**specs)
    v = torch.linalg.qr(torch.randn(9,13,4,**specs))[0]
    g[1] = g[1]@v[1]@v[1].T
    g[2] -= g[2]@v[2]@v[2].T
    g[0] = 0.
    x = -.1*g
    d = torch.randn(9,5,4,**specs)
    d[3] = -x[3]@v[3]
    d[4] = 0.
    z,_,_,_ = solve(g,x,v,d,1.,1e6)
    exact = []
    for k in range(1,len(x)):
        c = torch.eye(13,**specs)+v[k]@v[k].T
        A = torch.kron(torch.eye(5,**specs),c.contiguous())
        b = g[k].flatten()[:,None]
        lhs = torch.cat((torch.cat((A,b),1),torch.cat((b.T,b.new_zeros(1,1)),1)),0)
        rhs = torch.cat((-((d[k]+x[k]@v[k])@v[k].T).flatten(),b.new_zeros(1)))
        exact.append(torch.linalg.solve(lhs,rhs)[:-1].reshape_as(x[k]))
    diff = norm(torch.stack(exact)-z[1:]).max()
    assert diff<1e-10 and (z[0]==0).all() and norm(z[3])<1e-10
    t,pre,ratio,_ = solve(g,x,v,d,1.,.35)
    err = dot(g,t).abs().max()
    risk = sq(pre+t@v)-sq(pre)
    loss = risk+sq(t)
    assert err<1e-11 and loss.max()<1e-10 and loss.min()<0
    assert (norm(t)<=.35*norm(x)+1e-10).all() and (ratio>.35).any()
    q = torch.linalg.qr(torch.randn(9,4,4,**specs))[0]
    basis_error = norm(solve(g,x,v@q,d@q,1.,.35)[0]-t).max()
    assert basis_error<1e-10
    assert solve(g,x,v,d,0.,.35)[0].abs().max()==0
    return dict(gate="pass",kkt_error=diff.item(),slope=err.item(),max_increase=loss.max().item(),
                basis_error=basis_error.item(),max_ratio=(norm(t)/norm(x).clamp_min(1e-22)).max().item())


if __name__=="__main__":
    output = check()
    base.write("check.json",output)
    print(output,flush=True)
