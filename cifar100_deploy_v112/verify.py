"""Independent historical and case-deleted losses, a derivative check, and a direct primal solve."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import minimize
from moments import Risk,Orthogonal
from allocation import Allocation
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from response_optimizer.frame import carry
from response_optimizer.readout import JointReadout


def risks():
    torch.manual_seed(68153)
    gap=derivative=0.
    for d in (6,12,35):
        y0=torch.arange(60)%10
        old=torch.randn(60,d,dtype=torch.float64)
        head=JointReadout(d,20,"cpu")
        head.observe(old,y0,10)
        labels=10+torch.arange(30)%10
        x=torch.randn(30,d,dtype=torch.float64)
        z=F.normalize(x+.2*torch.randn_like(x),dim=1)
        fn=Risk(head,x,labels)
        costs,(q,w,rho,lev)=fn.terms(z,detail=True)
        moved,_=carry(head,x,z,labels,True)
        moved.observe(z,labels,20)
        full=F.normalize(old,dim=1)@q
        target=F.one_hot(y0,20).double()
        expected=(moved(full)-target).square().sum()/len(old)
        torch.testing.assert_close(moved(z),F.pad(z@q.T,(0,1),value=1.)@w)
        design=F.pad(torch.cat([full,z]),(0,1),value=1.)
        Y=F.one_hot(torch.cat([y0,labels]),20).double()
        errors=[]
        eye=torch.eye(d+1,dtype=x.dtype)
        eye[-1,-1]=0.
        for i in range(len(old),len(design)):
            mask=torch.arange(len(design))!=i
            u=design[mask]
            theta=torch.linalg.solve(u.T@u+rho*eye,u.T@Y[mask])
            errors.append((design[i]@theta-Y[i]).square().sum())
        gap=max(gap,float((costs-torch.stack([expected,torch.stack(errors).mean()])).abs().max()))
        r,grads=fn.differentiate(z)
        for _ in range(9):
            direction=F.normalize(torch.randn_like(z),dim=1)
            eps=1.e-5
            slope=(fn.terms(z+eps*direction)-fn.terms(z-eps*direction))/(2*eps)
            actual=torch.stack([(g*direction).sum() for g in grads])
            derivative=max(derivative,float((actual-slope).abs().max()))
    # Repeated singular values test the divided-sum polar rule.
    assert torch.autograd.gradcheck(Orthogonal.apply,torch.eye(4,dtype=torch.float64).requires_grad_())
    print("90 deleted fits, 27 paired derivatives and a repeated spectrum",gap,derivative)
    assert gap<1.e-10 and derivative<1.e-7


def directions():
    torch.manual_seed(41903)
    largest=angle=0.
    for i in range(32):
        rand=lambda:[torch.randn(k,dtype=torch.float64) for k in (2,3,4)]
        directions=rand()
        a=rand()
        b=[-y for y in a] if i%7==0 else rand()
        obj=Allocation(directions,a,b)
        tau=(1+i%10)/20.
        choice,log=obj.solve(tau)
        final=obj.move(choice)
        rev=obj.move(choice,True)
        for x,y,z in zip(directions,final,rev):
            torch.testing.assert_close(y.norm(),x.norm())
            torch.testing.assert_close(z.norm(),x.norm())
            angle=max(angle,abs(float((x-y).norm()-(x-z).norm())))
        assert log["cosine"]>=np.sqrt(1.-tau**2)-1.e-10
        assert min(log["old"],log["current"])>=-1.e-10 and abs(log["gap"])<1.e-10
        # On a sphere ||v-u||²/2 = 1-uᵀv. Only the latter gives the exact
        # affine extension to the ball. Verify both formulations independently.
        u=np.concatenate([(x/x.norm()).numpy() for x in directions])
        g=np.array([np.concatenate([(-x.norm()*y).numpy() for x,y in zip(directions,k)])
                    for k in (a,b)])
        bounds=((0,2),(2,5),(5,9))
        ns=np.array([np.linalg.norm(g[:,l:r],axis=1) for l,r in bounds])
        g/=ns.sum(axis=0)[:,None]
        h=(ns/ns.sum(axis=0)).max(axis=1)
        scale=np.concatenate([np.full(r-l,rate) for (l,r),rate in zip(bounds,h)])
        def gains(x):
            return g@(x[:-1]-u)-x[-1]
        def radii(x):
            return np.array([1.-(x[l:r]@x[l:r]) for l,r in bounds])
        def axis_derivative(x):
            out=np.zeros((len(bounds),len(x)))
            for j,(l,r) in enumerate(bounds):
                out[j,l:r]=-2.*x[l:r]
            return out
        for sphere in (True,False):
            def loss(x):
                if sphere:
                    return np.sum(scale*(x[:-1]-u)**2)/(2*tau)-x[-1]
                return np.dot(scale*u,u-x[:-1])/tau-x[-1]
            def jac(x):
                return np.r_[scale*((x[:-1] if sphere else 0.)-u)/tau,-1.]
            sol=minimize(loss,np.r_[u,0.],jac=jac,method="SLSQP",
                         constraints=[dict(type="ineq",fun=gains,jac=lambda x:np.c_[g,[-1.,-1.]]),
                                      dict(type="eq" if sphere else "ineq",fun=radii,jac=axis_derivative)],
                         options=dict(ftol=1e-10,maxiter=300))
            assert sol.success and min(gains(sol.x))>=-1e-8 and max(abs(radii(sol.x)))<1e-8,(
                i,sphere,sol.message,gains(sol.x),radii(sol.x),log["objective"]+sol.fun)
            largest=max(largest,abs(log["objective"]+sol.fun))
    print("32 sphere and 32 ball programs",largest,"mirrored movement error",angle)
    assert largest<1.e-7 and angle<1.e-9


if __name__=="__main__":
    torch.set_num_threads(1)
    risks()
    directions()
