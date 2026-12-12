"""Compare the projected step to direct convex solves, and the gauge to an explicit Jacobian."""
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.optimize import minimize

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from response_control.budget import solve,evaluate,obstruction
from response_control.step_budget import Product,gram


def direct(d,c,g,P,keep):
    def obj(x):
        return np.linalg.norm(x-d)**2+np.linalg.norm(P@(x+c))**2
    def grad(x):
        return 2.*(x-d+P@(x+c))
    cons=[dict(type="ineq",fun=lambda x:d@d-x@x,jac=lambda x:-2.*x)]
    if keep and g@g>0:
        cons.append(dict(type="eq",fun=lambda x:g@(x-d),jac=lambda x:g))
    ans=minimize(obj,d,method="SLSQP",jac=grad,constraints=cons,
                 options=dict(maxiter=700,ftol=5.e-12))
    if not ans.success:
        raise ValueError(ans.message)
    return ans.fun,ans.x


def test():
    rng=np.random.default_rng(12399)
    deltas=[]
    n=9
    boundary=0
    for trial in range(100):
        r=trial%(n+1)
        basis=np.linalg.qr(rng.normal(size=(n,n)))[0][:,:r]
        P=basis@basis.T
        mat=rng.normal(size=(3,n))
        mat[0]/=np.linalg.norm(mat[0])
        mat[1]*=[.02,.5,1.2][trial%3]
        if trial%11==0:
            mat[2]=0.
        d,c,g=mat
        a,b=mat@P,mat@(np.eye(n)-P)
        grams=np.stack([a@a.T,b@b.T])
        for keep,past in ((True,True),(False,True),(True,False)):
            coeff,t=solve(grams.tolist(),keep,past)
            boundary+=t<1.
            value,r2,action=evaluate(grams,coeff,past)
            x=np.array(coeff[0])@a+np.array(coeff[1])@b
            offset=c if past else c*0.
            expect,y=direct(d,offset,g,P,keep)
            initial=P@(d+offset)
            difference=np.linalg.norm(initial)**2-np.linalg.norm(P@(x+offset))**2
            lower=2.*np.linalg.norm(x-d)**2+np.linalg.norm(P@(x-d))**2
            if keep:
                blocked,floor=obstruction(grams,past)
                assert np.linalg.norm(P@(x+offset))**2>=floor-1.e-10
                if not blocked:
                    assert floor<1.e-10
                    free=(np.eye(n)-P)@g
                    exact=-P@offset
                    if free@free>1.e-12:
                        exact+=free*(g@(d-exact))/(free@free)
                    assert exact@exact<=d@d+1.e-10 and abs(g@(d-exact))<1.e-10
            deltas.append([abs(value-expect),max(0.,r2-d@d),abs(action-g@d) if keep else 0.,
                           max(0.,lower-difference),np.linalg.norm(y-x)])
    print(len(deltas),"convex solves",boundary,"active radii",np.max(deltas,axis=0))
    assert (np.max(deltas,axis=0)<np.array([2.e-8,1.e-9,1.e-10,1.e-9,1.e-4])).all()
    for d in (np.zeros(4),np.arange(4.)):
        a=np.stack((d,np.ones(4),2*d))
        m=np.array([a@a.T,np.zeros((3,3))])
        q,_=solve(m.tolist())
        np.testing.assert_allclose(np.array(q[0])@a,d)


def gauge():
    torch.manual_seed(774565)
    largest=0.
    for r in (1,2,3):
        for t in range(10):
            m,n,k=7,9,4
            a,b=torch.randn(r,n,dtype=torch.double),torch.randn(m,r,dtype=torch.double)
            u=torch.linalg.qr(torch.randn(n,k,dtype=torch.double))[0]
            op=Product(a,b,u)
            eye=torch.eye(r*(m+n),dtype=torch.double)
            X,Y=op.unpack(eye)
            J=((b@X+Y@a)@u).flatten(1).T
            P=torch.linalg.pinv(J)@J
            largest=max(largest,float((P-op(eye)).abs().max()))
            alt=Product(a,b,u,True)
            gauge=torch.randn(r,r,dtype=torch.double)
            vector=torch.cat(((-gauge@a).flatten(),(b@gauge).flatten()))[None]
            assert op(vector).norm()<1.e-11 and alt(vector).norm()>1.e-8
    assert largest<1.e-10
    print("30 explicit factor Jacobians and null directions",largest)
    for n in (254,256,257,1076,11003):
        x=torch.randn(3,n)
        torch.testing.assert_close(gram(x),x.double()@x.double().T,atol=.0001,rtol=2.e-5)


if __name__=="__main__":
    torch.set_num_threads(1)
    test()
    gauge()
