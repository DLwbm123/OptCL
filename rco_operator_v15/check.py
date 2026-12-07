import numpy as np
import torch
from scipy.optimize import minimize
from data import World
from methods import update, stats, evaluate, ARMS
from solver import quadratic, operator

def run():
    for s,n,h,k,b in [(1,1,.5,1,.02),(0,1,1,0,.02),(1,0,2,0,.02),(1,0,2,1,0)]:
        a=operator(*[np.array([[x]],float) for x in (s,s+n,h,k)],b)[0].item()
        target=min(s/((s+n)*h),1/np.sqrt(s+n))
        if k: target=min(target,np.sqrt(2*b/((s+n)*k)))
        assert abs(a-target)<2e-8
    m=np.array([[1.,.3],[.3,.7]])
    s=np.array([[.6,-.1],[-.1,.4]])
    h=np.array([[.5,.1],[.1,1.]])
    k=np.array([[.7,-.2],[-.2,.1]])
    p,(lam,rho),res=operator(s,m,h,k,.02)
    assert np.linalg.norm(m@p@(h+lam*k+rho*np.eye(2))-s)<1e-9
    def objective(x):
        a=x.reshape(2,2)
        return .5*np.trace(a@h@a.T@m)-np.trace(s@a)
    def costs(x):
        a=x.reshape(2,2)
        return [.02-.5*np.trace(a@k@a.T@m),1-np.trace(a@a.T@m)]
    ref=minimize(objective,np.zeros(4),constraints=[dict(type='ineq',fun=costs)],
                 method='SLSQP',options={'ftol':1e-13,'maxiter':200})
    assert ref.success and abs(ref.fun-objective(p))<1e-9
    assert np.linalg.norm(quadratic(np.eye(2),np.eye(2),np.eye(2),0)[0])==0
    assert np.linalg.norm(quadratic(np.eye(2),np.eye(2),np.diag([1.,0]),0)[0][:,0])<1e-12
    o,t=World(200000,5,'main').generate()
    z=o['z']
    g,_,n,_=stats(z)
    u=sum(z[i].T@z[j] for i in range(8) for j in range(8) if i!=j)/56
    assert np.allclose(g.T@g-n,u,rtol=1e-12,atol=1e-14)
    for b in (0,.005,.02,.1):
        for arm in ARMS:
            d,meta=update(arm,o,b,'old',(.01,.001),t if arm.startswith('oracle') or arm=='pilot_exact' else None)
            assert not meta[-1],(arm,b)
            true=evaluate(d,t)[0]
            optimum=-np.linalg.solve(t['h'],t['mu'].T).T
            def loss(w):
                r=w-optimum
                return .5*np.sum((r@t['h'])*r)
            assert abs(loss(np.zeros_like(d))-loss(d)-true)<1e-12
            used=t['k'] if arm.startswith('oracle') or arm=='pilot_exact' else o['k']
            if arm!='adam':
                assert .5*np.sum(d*(d@used))<=b+2e-10,(arm,b)
            assert np.linalg.norm(d)<=1+2e-10
    # A mean-loss hook must undo averaging before the per-sub-batch reduction.
    x=torch.randn(16,6,device='cuda',dtype=torch.float64)
    w=torch.randn(3,6,device='cuda',dtype=torch.float64,requires_grad=True)
    q=torch.eye(6,device='cuda',dtype=torch.float64)[:,:4]
    out=x@w.T
    hook=torch.autograd.grad(out.square().sum(1).mean(),out)[0]
    for xx,dy in zip(x.chunk(4),hook.chunk(4)):
        independent=torch.autograd.grad((xx@w.T).square().sum(1).mean(),w)[0]@q
        torch.testing.assert_close(independent,4*dy.T@(xx@q))
    return 'FP64 scalar, KKT, independent SLSQP, degenerate budgets, U-statistic, direct loss, feasible steps and projected hook passed'
