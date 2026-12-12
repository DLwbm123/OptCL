"""Check the eliminated domain problem against a spectral box least-squares fit."""
from pathlib import Path
import sys
from scipy.optimize import lsq_linear
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from domain import coefficients, affine, factor


def check():
    torch.set_num_threads(1)
    torch.manual_seed(127)
    errors = []
    for i in range(40):
        n,d,k = 32,6,3
        h = affine(torch.randn(24,d))
        x = affine(torch.randn(n,d))
        history = h.T@h/len(h)
        tri = factor(x,history)
        target = torch.randn(n,k,dtype=torch.double)
        rows = torch.randn(3,n,k,dtype=torch.double)
        if i%2:
            rows[0] *= 0.
        a,log = coefficients(rows,target,x,tri)
        # ||R_perp(Z-Da)||² + ||R_parallel(Da)||² + ||Da||².
        # Independent PSD square root with all eigenvalues checked.
        p = x@torch.linalg.inv(tri@tri.T)@x.T
        e,v = torch.linalg.eigh(p)
        assert e.min()>-1.e-10 and e.max()<1+1.e-10
        root0 = (v*(1.-e).clamp_min(0.).sqrt())@v.T
        root1 = (v*e.clamp_min(0.).sqrt())@v.T
        A = torch.cat([(root0@rows).flatten(1),(root1@rows).flatten(1),rows.flatten(1)],1).T
        b = torch.cat([(root0@target).flatten(),target.new_zeros(2*n*k)])
        sol = lsq_linear(A.numpy(),b.numpy(),bounds=(0.,1.),method="bvls")
        errors.append(abs(2*sol.cost-log["loss"])/max(1,2*sol.cost))
    assert max(errors)<1.e-10
    print("Maximum relative objective error",max(errors))


if __name__=="__main__":
    check()
