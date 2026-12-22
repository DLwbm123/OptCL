"""Test against full-space KKT systems, an independent epigraph solver and restarts."""
from copy import deepcopy
import numpy as np
from scipy.optimize import minimize
import torch
from optimizer import modes,split_energy,search,solution,Epigraph,AdaptiveMetric,distance_bound

torch.set_num_threads(1)
torch.manual_seed(5432)


def dense(p,n,k):
    i=torch.eye(p.numel(),dtype=p.dtype)
    lo,hi=0.,1.
    for _ in range(51):
        t=.5*(lo+hi)
        y,z=torch.linalg.solve((1.-t)*i+t*k,(1.-t)*torch.stack([p,n],1)).T
        if n@z>0.:
            y=y-((n@y).clamp_min(0.)/(n@z))*z
        if (y-p).square().sum()<(y@k@y):
            lo=t
        else:
            hi=t
    return y


def primal(p,n,k):
    p,n,k=p.numpy(),n.numpy(),k.numpy()
    fun=lambda x:x[-1]
    slope=lambda x:np.r_[np.zeros_like(p),1.]
    def feasible(x):
        y=x[:-1]
        return np.array([-y@n,x[-1]-(y-p)@(y-p),x[-1]-y@k@y])
    def jac(x):
        y=x[:-1]
        return np.array([np.r_[-n,0.],np.r_[2.*(p-y),1.],np.r_[-2.*k@y,1.]])
    res=minimize(fun,np.r_[np.zeros_like(p),p@p],jac=slope,
                 constraints=[dict(type="ineq",fun=feasible,jac=jac)],
                 method="SLSQP",options=dict(maxiter=300,ftol=1.e-11))
    assert np.min(feasible(res.x))>=-2.e-8
    return res.fun


def draw(*s):
    return torch.randn(*s,dtype=torch.double)


# A generic approximate point need not attain the exact weighted minimum.
# Old gap-only radii need not cover it, even with one coordinate and no normal.
j=torch.tensor(1.e-4,dtype=torch.double)
point=1.+j
best=1./(1.+j)
part=(point-1.).square()
gap=(j.square()*point.square()-part).clamp_min(0.)
legacy=(gap+part).sqrt()
correct=distance_bound((point-1.).reshape(1),j.new_ones(()),gap)
assert legacy<point-best<=correct
print("scalar: gap term, error, corrected bound",float(legacy),float(point-best),float(correct))

test=direct=active=reject=0
worst=max_bound=objective=0.
for m,n in ((1,6),(6,1),(3,4),(4,3),(4,4),(9,8)):
    d=m*n
    for j in range(24):
        a,b=draw(m,min(m,3))*.08,draw(n,min(n,3))*.08
        if j%8==0:
            a.zero_()
            b.zero_()
        if j%6==0 and m>1:
            a[:,1]=a[:,0]
        scale=torch.tensor([1.,1./81,1.,.35][j%4],dtype=torch.double)
        p=draw(m,n)
        p/=p.norm()
        normal=draw(m,n)
        normal/=normal.norm()
        if j%7==0:
            normal.zero_()
        if j==3:
            normal=p.clone()
        if j==4:
            p.zero_()
        k=(scale.reciprocal()-1.)*torch.eye(d,dtype=p.dtype)+128./scale*(
           torch.kron(a@a.T,torch.eye(n,dtype=p.dtype))+torch.kron(torch.eye(m,dtype=p.dtype),b@b.T))
        system=modes(a,b,scale,128.)
        data=split_energy(p,normal,*system)[None]
        sol=search(data,44)[0]
        x,f,g,bound=solution(p,normal,system,a,b,scale,128.,sol)
        y=dense(p.flatten(),normal.flatten(),k)
        error=float((x.flatten()-y).norm())
        # Arbitrary primal/dual mismatch, checked against the independent optimum.
        for displace in (.0001,.1):
            trial=x+displace*draw(m,n)
            trial=trial-normal*(normal*trial).sum().clamp_min(0.)
            for t0 in (0.,.48,.997):
                price=.1
                first=(trial-p).square().sum()
                second=trial.flatten()@k@trial.flatten()
                low=(1.-t0)+t0*(scale.reciprocal()-1.)
                gap=(max(first,second)-(1.-t0)*first-t0*second-
                     2.*(1.-t0)*price*(trial*normal).sum()).clamp_min(0.)
                residual=(1.-t0)*(trial-p+price*normal).flatten()+t0*(k@trial.flatten())
                assert (trial.flatten()-y).norm()<=distance_bound(residual,low,gap)+1.e-9
        worst=max(worst,error)
        max_bound=max(max_bound,float(bound))
        assert (x*normal).sum()<=1.e-11
        assert error<1.e-8 and error<float(bound)+1.e-9
        if d<=16 and normal.norm()>0.:
            exact=primal(p.flatten(),normal.flatten(),k)
            gap=abs(float(max(f,g))-exact)
            objective=max(objective,gap)
            assert gap<5.e-7
            direct+=1
        _,_,_,bad=solution(p,normal,system,a,b,scale,128.,search(data,0)[0])
        reject+=int(bad>.001)
        test+=1
        active+=int(sol[1]>0.)
print("KKT, multiplier, distance, bound, primal, objective, zero-round rejected",
      test,active,worst,max_bound,direct,objective,reject)
assert reject>30 and active>10

updates=reloads=0
peak=0.
for dtype in (torch.float32,torch.float64):
    for penalty in (0.,128.):
        def matrix(m,n,r):
            return torch.randn(m,r,dtype=dtype)@torch.randn(r,n,dtype=dtype)/n**.5
        a=[torch.nn.Parameter(x) for x in [matrix(24,30,2),matrix(9,8,1).reshape(9,2,2,2),
            torch.randn(7,24,dtype=dtype)/5,torch.zeros(9,dtype=dtype),torch.ones((),dtype=dtype)]]
        b,c=deepcopy(a),deepcopy(a)
        opts=dict(penalty=penalty,prior=80,span=4)
        p,q,r=Epigraph(a,**opts),Epigraph(b,**opts),AdaptiveMetric(c,**opts)
        for stage in range(3):
            for t in range(21):
                for j,(x,y,z) in enumerate(zip(a,b,c,strict=True)):
                    g=torch.randn_like(x) if t!=8 else torch.zeros_like(x)
                    if j==2:
                        g-=g.mean(0)
                    x.grad=y.grad=z.grad=g
                for opt in (p,q,r):
                    opt.step()
                for x,y,z in zip(a,b,c,strict=True):
                    assert torch.equal(x,y)
                    if stage==0 or penalty==0. or x.ndim<2:
                        assert torch.equal(x,z)
                if t==9:
                    state=deepcopy(p.state_dict())
                    p=Epigraph(a,**opts)
                    p.load_state_dict(state)
                    reloads+=1
                updates+=1
            rec=p.finish_task()
            q.finish_task()
            ref=r.finish_task()
            assert rec["history_bytes"]==ref["history_bytes"]
            assert len(rec["epigraph"])==(3 if penalty and stage else 0)
            if stage==0:
                assert rec["dual"]==ref["dual"]
            for row in rec["epigraph"]:
                data=dict(zip(rec["epigraph_fields"],row,strict=True))
                assert data["count"]==data["accepted"]==21
                peak=max(peak,data["peak_total"])
                assert data["peak_total"]<=.001 and data["peak_excess"]<=.001
            state=deepcopy(p.state_dict())
            p=Epigraph(a,**opts)
            p.load_state_dict(state)
            reloads+=1
print("updates, reloads, peak",updates,reloads,peak)
