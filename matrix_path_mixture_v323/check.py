"""Independent primal partition, fold arithmetic, optimizer restore and timing."""
from copy import deepcopy
import numpy as np
import torch
from optimizer import PathMixture,RowDual,maximize,certify,evidence,observe
torch.set_num_threads(1)
torch.manual_seed(70123)


def reference(u,c):
    # On each half of the lower envelope, project onto each line and intersect pairs.
    best=-np.inf
    for j in range(2):
        h=np.array([[-1.,0.],[0.,-1.],[1.,1.],c,u[j]-u[1-j]])
        b=np.array([0.,0.,1.,0.,0.])
        candidates=[u[j],np.zeros(2)]
        for i,d in enumerate(h):
            if d@d>0.:
                candidates.append(u[j]-d*((u[j]@d-b[i])/(d@d)))
            for k in range(i):
                mat=h[[i,k]]
                if abs(np.linalg.det(mat))>1.e-13:
                    candidates.append(np.linalg.solve(mat,b[[i,k]]))
        for x in candidates:
            if (h@x<=b+1.e-11).all():
                f=(u@x).min()-.5*x@x
                if f>best:
                    best,result=f,x
    return result,best


rng=np.random.default_rng(8132)
worst=gapmax=0.
for i in range(360):
    u=rng.normal(size=(2,2))*(.0001,1.,6.,20.)[i%4]
    if i%5==1:
        u[1]=u[0]
    if i%7==2:
        u[1]=-u[0]
    if i%13==3:
        u.fill(0.)
    c=rng.normal(size=2)
    if i%3==2:
        c[0]=0.
    if i%11==5:
        c.fill(0.)
    a,t,score,gap,v=maximize(u,c)
    x,f=reference(u,c)
    worst=max(worst,np.linalg.norm(a-x))
    gapmax=max(gapmax,gap)
    assert abs(f-score)<1.e-8 and gap<1.e-9 and v<1.e-10
    for b in (0.,.37,1.):
        y=a*.8
        _,eps,v=certify(u,c,y,b)
        assert v<1.e-10 and np.linalg.norm(x-y)<=np.sqrt(2.*eps)+2.e-7
assert worst<2.e-7
print("360 projections + 1080 perturbed checks, max coefficient distance, gap",worst,gapmax)

# Compare streaming evaluation to explicit one-step-ahead cosine measurements.
q=torch.randn(7,4,dtype=torch.double)
s=dict(audit=q.new_zeros(1),vote=q.new_zeros((2,5)),recent=q.clone())
s["global"]=q.clone()
log=[[],[]]
path=[]
for i in range(77):
    g=torch.randn_like(q)
    observe(s,g,q,5)
    if i>=5:
        a=torch.stack(path[:5]).mean(0)
        for z in path[5:]:
            a=.8*a+.2*z
        vals=[-(g*(val-q)).sum()/(g.norm()*(val-q).norm()) for val in (a,torch.stack(path).mean(0))]
        log[(i//5)%2].append(torch.stack(vals))
    q=q+torch.randn_like(q)
    path.append(q.clone())
    s["audit"]+=1.
    s["recent"].lerp_(q,1./min(5,i+1))
    s["global"].lerp_(q,1./(i+1))
for j,values in enumerate(log):
    x=torch.stack(values)
    torch.testing.assert_close(evidence(s)[j],x.sum(0)/x.norm(dim=0),rtol=1.e-11,atol=1.e-11)
print("77-step explicit arithmetic and recent means agree")


def params(origin):
    return [torch.nn.Parameter(x.detach().clone()) for x in origin]


def restore(previous,opt,opts):
    ps=params(previous)
    op=PathMixture(ps,**opts)
    op.load_state_dict(deepcopy(opt.state_dict()))
    return ps,op


recoveries=steps=accepted=rejected=moved=0
for dtype in (torch.float32,torch.float64):
    for count in (2,17,49):
        opts=dict(phase_steps=count,span=3,rank=3,prior=0.,condition=True)
        a=params([torch.randn(*shape,dtype=dtype) for shape in ((12,9),(7,2,3,3),(7,),(2,1))])
        first=params(a)
        control=RowDual(first,span=3,rank=3,prior=0.,condition=True)
        ma=PathMixture(a,**opts)
        b=params(a)
        mb=PathMixture(b,**dict(opts,phase_steps=None))
        for phase in range(4):
            for k in range(count):
                if k==count//2:
                    a,ma=restore(a,ma,opts)
                    recoveries+=1
                grads=[torch.randn_like(x) for x in a]
                for ps,opt in [(a,ma),(b,mb)]+([(first,control)] if phase==0 else []):
                    for p,g in zip(ps,grads,strict=True):
                        p.grad=g
                    opt.step()
                steps+=1
                if k+1<count or phase==0:
                    assert all(torch.equal(x,y) for x,y in zip(a,b,strict=True))
            if phase==0:
                assert all(torch.equal(x,y) for x,y in zip(a,first,strict=True))
                control.finish_task()
            before=[x.detach().clone() for x in a]
            a,ma=restore(a,ma,opts)
            recoveries+=1
            try:
                ma.step()
            except RuntimeError:
                pass
            else:
                raise AssertionError("extra step before close")
            sa,sb=ma.finish_task(),mb.finish_task()
            assert sa["before_readout"] and not sb["before_readout"]
            assert sa["mixture"]==sb["mixture"]
            assert sa["prior_stats"]==sb["prior_stats"]
            assert all(torch.equal(x,y) and torch.equal(x,z) for x,y,z in zip(a,b,before,strict=True))
            assert all("recent" not in d and "global" not in d and "vote" not in d for d in ma.state.values())
            r=sa["mixture"]
            if count<4 or phase==0:
                assert r=={"blocks":0}
            elif r["accepted"]:
                assert r["blocks"]==3 and r["bound"]<=.0005 and r["excess"]<=.0005
                assert r["score"]>=-1.e-10
                accepted+=1
                moved+=int(r["ratio"]>0.)
            else:
                rejected+=1
            a,ma=restore(a,ma,opts)
            recoveries+=1
assert accepted+rejected==12 and accepted>=10 and moved>0
print(steps,"steps,",recoveries,"reloads,",accepted,"accepted,",moved,"moved,",rejected,"rejected")
