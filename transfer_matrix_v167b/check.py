"""Compare with a dense KKT solution in current-null coordinates."""
from plane import setup, base, factors, solve_both
from matrix import tr,norm,dot,sq
import torch


if __name__=="__main__":
    setup()
    torch.manual_seed(16754)
    spec = dict(device="cuda",dtype=torch.float64)
    g = torch.randn(6,4,12,**spec)
    vs = torch.linalg.qr(torch.randn(6,12,3,**spec))[0]
    y = torch.linalg.qr(torch.randn(6,12,12,**spec))[0]
    c,h = y[:,:,:3],y[:,:,3:]
    vs[0] = c[0]
    g[1] = g[1] @ c[1] @ tr(c[1])
    g[2] = 0
    d = torch.randn(6,4,3,**spec)
    x = -.12*g
    b,a = factors(vs,c,1.)
    z,r,_ = solve_both(g,x,vs,d,c,b,a,1e6)
    assert norm(z[:3]).max()<1e-10
    errors = []
    for i in range(3,6):
        u = h[i].T@vs[i]
        A = torch.kron(torch.eye(4,**spec),(torch.eye(9,**spec)+u@u.T).contiguous())
        e = (g[i]@h[i]).flatten()[:,None]
        lhs = torch.cat((torch.cat((A,e),1),torch.cat((e.T,e.new_zeros(1,1)),1)),0)
        rhs = torch.cat((-(r[i]@u.T).flatten(),e.new_zeros(1)))
        dense = torch.linalg.solve(lhs,rhs)[:-1].reshape(4,9)@h[i].T
        errors.append(norm(dense-z[i]).item())
    cap,_,_ = solve_both(g,x,vs,d,c,b,a,.35)
    err = dot(g,cap).abs().max().item()
    current = norm(cap@c).max().item()
    assert max(max(errors),err,current)<1e-10
    assert (norm(cap)<=.35*norm(x)+1e-11).all()
    assert (sq(r+cap@vs)+sq(cap)<=sq(r)+1e-11).all()
    obj = dict(gate="pass",kkt=max(errors),current=current,gradient=err)
    base.write("check.json",obj)
    print(obj)
