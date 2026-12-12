"""Independent finite differences and SLSQP checks on small CPU problems."""
import numpy as np
import torch
from scipy.optimize import minimize
from types import SimpleNamespace
from risk import Competition, feature
from dual import solve, value


def ridge_check():
    torch.manual_seed(7)
    d = 21
    old = feature(torch.randn(120,d))
    z = torch.nn.functional.one_hot(torch.arange(120)%8,12).double()
    head = SimpleNamespace(gram=old[:,:-1].T@old[:,:-1],rhs=old[:,:-1].T@z,
                           active=8,counts=z.sum(0))
    points = [torch.randn(64,d) for _ in range(4)]
    y = 8+torch.arange(64)%4
    r = Competition(head,y,points[0],4)
    _,b = r.predict(points)
    mx = 0.
    for i in range(3):
        dx = feature(points[i+1])-feature(points[i])
        e = 1.e-5
        v = []
        for sign in (-1.,1.):
            x = torch.cat((old,r.x+e*sign*dx))
            k = x[:,:-1]-x[:,:-1].mean(0)
            sqrt_penalty = (k.square().sum()/d).sqrt()
            pseudo = torch.eye(d+1,dtype=torch.double)[:-1]*sqrt_penalty
            target = torch.cat((z,r.y,torch.zeros(d,12)))
            beta = torch.linalg.lstsq(torch.cat((x,pseudo)),target).solution
            pred = x@beta
            v.append(pred[:120,8:].square().sum()+pred[120:,:8].square().sum())
        mx = max(mx,abs(float((v[1]-v[0])/(2*e*r.base.sum()))+2*b[i]))
    print("cross-score derivative error",mx)
    assert mx<2.e-8


def dual_check():
    rng = np.random.default_rng(9328)
    worst = 0.
    for i in range(100):
        mat = rng.normal(size=(8,3))
        r = rng.normal(size=8)
        risk = rng.normal(size=(10,3))
        s = rng.normal(size=10)
        if i%5==0:
            risk[:,0] = risk[:,1]
        if i%9==0:
            mat[:,2] = mat[:,1]
        if i%10==2:
            risk[:2,:] = 0.
            s[2:] = 0.
            risk[:,:] = np.abs(risk)
        p = (mat.T@mat/(r@r),mat.T@r/(r@r))
        q = (risk.T@risk/(s@s),risk.T@s/(s@s))
        for arm in ("guard","balanced"):
            a,rep = solve(p,q,arm)
            if arm=="guard":
                test = minimize(lambda x:value(p,x),np.zeros(3),method="SLSQP",
                                constraints={"type":"ineq","fun":lambda x:1.-value(q,x)},
                                bounds=[(0.,1.)]*3,options={"ftol":1.e-12,"maxiter":500})
                assert value(q,a)<=1.+1.e-8
                if i%10==2:
                    assert np.linalg.norm(a)<1.e-6
                    continue
                obj = value(p,a)
            else:
                test = minimize(lambda x:x[3],np.array([.0,.0,.0,1.]),method="SLSQP",
                                constraints={"type":"ineq","fun":lambda x:np.array([
                                  x[3]-value(p,x[:3]),x[3]-value(q,x[:3])])},
                                bounds=[(0.,1.)]*3+[(None,None)],options={"ftol":1.e-12,"maxiter":500})
                obj = max(value(p,a),value(q,a))
            worst = max(worst,abs(obj-test.fun))
            assert abs(obj-test.fun)<1.e-6, (i,arm,obj,test)
    print("max objective difference",worst)


if __name__=="__main__":
    torch.set_num_threads(1)
    ridge_check()
    dual_check()
