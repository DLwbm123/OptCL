"""Independent CPU checks on synthetic data, no images or checkpoints."""
import torch
from scipy.optimize import minimize
import numpy as np
from centers import extension,solve_shift,fit,centered,MARGIN

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(810821)
worst=0.
qgap=0.
trials=0
for k in (10,20,30,60,100):
    d=k+9
    for _ in range(5):
        pts=torch.randn(k,d)
        z=torch.randn(3*d,d)
        cov=z.T@z+torch.eye(d)
        rhs=torch.randn(d,10)
        targets=torch.randn(k,10)
        w,b,lift,v=extension(pts,cov,rhs,targets)
        # Solve the full indefinite KKT system, including the intercept.
        h=torch.nn.functional.pad(cov,(0,1,0,1))
        m=torch.cat((pts,torch.ones(k,1)),dim=1)
        kkt=torch.cat((torch.cat((h,m.T),1),torch.cat((m,torch.zeros(k,k)),1)))
        sol=torch.linalg.solve(kkt,torch.cat((rhs,torch.zeros(1,10),targets)))
        err=(sol[:d+1]-torch.cat((w,b[None]))).abs().max()
        worst=max(worst,float(err))
        assert err<1.e-7
        if k>10:
            p=v[-10:,-10:]
            lower=torch.rand(10)+.1
            opt,res=solve_shift(p,lower)
            H=(p/p.norm()).numpy()
            t=lower.numpy()
            obj=lambda x: .5*x@(H@x)
            out=minimize(obj,t,jac=lambda x:H@x,bounds=[(x,None) for x in t],
                         method="SLSQP",options={"ftol":1.e-13,"maxiter":1000})
            assert out.success,(k,out.message)
            diff=abs(obj(out.x)-obj(opt.numpy()))
            assert diff<1.e-8 and (opt>=lower).all()
            qgap=max(qgap,diff)
        trials+=1
print("KKT systems",trials,worst,"shift optima",qgap)
collision=pts.clone()
collision[1]=collision[0]
try:
    extension(collision,cov,rhs,targets)
except ArithmeticError:
    print("duplicate centers rejected")
else:
    raise AssertionError("incompatible mean constraints were accepted")
for noise in (.025,.25,1.,2.):
    old={}
    past=[]
    yy=[]
    energy=0.
    count=0
    n=28
    for t in range(10):
        y=torch.arange(10).repeat(n)
        x=torch.randn(10,128)[y]+noise*torch.randn(len(y),128)+.1
        z=torch.randn(len(y),10)
        w,b,new,log=fit(x,y,z,old,"anchored")
        assert log["margin"]>=MARGIN-1.e-4
        if t:
            direct=torch.cat(past)@w.double()+b.double()
            energy+=float(direct.square().sum())
            assert abs(energy-new["debt"])<1.e-7*(energy+1.)
            assert torch.equal(old["w"],new["w"][:,:-10])
        past.append(x)
        yy.append(y+10*t)
        old=new
        scores=torch.cat(past)@new["w"].double()+new["b"].double()
        sign=scores.argmax(1)!=torch.cat(yy)
        err=float(sign.double().mean())
        assert err<=log["bound"]+1.e-9
        count+=len(sign)
    print("noise",noise,"observations",count,"fixed-coordinate error",err,"bound",log["bound"])
