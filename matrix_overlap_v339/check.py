"""Independent dense checks, reference geometries and deterministic task switches."""
import copy
import json
import math
from pathlib import Path
import signal
import sys
import time
import torch
from scipy.optimize import brentq

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from matrix_evidence.optimizer import ContinualMatrix,descent,factors
from matrix_overlap_v339.optimizer import OverlapMatrix
from matrix_overlap_v339.overlap import prepare,solve


def dense_spaces(f):
    s,u=torch.linalg.eigh(f @ f.T)
    p=float(s[-1])
    groups=[]
    for i,x in enumerate(s):
        if not groups or float(x-s[groups[-1][0]])>1.e-10*p:
            groups.append([])
        groups[-1].append(i)
    return [(u[:,g]@u[:,g].T,float(s[g].mean().clamp_min(0.)),len(g)) for g in groups]


def reference(p,g,f,h,penalty,allow):
    # Dense projector representation. No thin-basis moments or solver code are reused.
    z=p-g*((g*p).sum().clamp_min(0.)/g.square().sum().clamp_min(1.e-100))
    cells=[]
    for u,a,m in dense_spaces(f):
        for v,b,n in dense_spaces(h):
            r=float(z.norm())*math.sqrt(m*n/p.numel())*allow
            cells.append((u,v,penalty*(a+b),r))

    def point(t):
        target=p-t*g
        result=torch.zeros_like(p)
        for u,v,w,r in cells:
            y=u@target@v
            j=float(y.norm())
            if j>r:
                y=y*((j+w*r)/(j*(1.+w)))
            result.add_(y)
        return result

    def work(t):
        return float((point(t)*g).sum())

    if work(0.)>0:
        end=2.*(1.+max(q[2] for q in cells))*float(p.norm()/g.norm())
        t=brentq(work,0.,end,xtol=1.e-14)
    else:
        t=0.
    return point(t),cells


def bound(x,p,g,cells,nu):
    y=x-g*((x*g).sum().clamp_min(0.)/g.square().sum().clamp_min(1.e-100))
    residual=y-p+nu*g
    for u,v,w,r in cells:
        block=u@y@v
        size=float(block.norm())
        if size>r:
            residual.add_(block,alpha=w*(1.-r/size))
    # Strong convexity and the exact normal-cone inequality. The numerical floor only
    # cushions test-roundoff. This is not an outward-rounded interval computation.
    r=float(residual.norm())
    gap=max(0.,float(-nu*(g*y).sum()))
    return float((x-y).norm())+.5*(r+math.sqrt(r*r+4.*gap))


def checks(dtype):
    torch.manual_seed(18145)
    tol=1.e-6 if dtype==torch.float64 else 1.e-3
    errors={}
    cases=0
    def note(k,v):
        value=float(v)
        assert math.isfinite(value),(k,value,cases)
        errors[k]=max(value,errors.get(k,0.))
    for m,n in [(1,7),(5,1),(4,11),(9,4),(7,7),(12,9)]:
        for variant in range(5):
            f=torch.randn(m,min(3,m),dtype=dtype)
            h=torch.randn(n,min(2,n),dtype=dtype)
            f=f/f.norm()
            h=h/h.norm()
            if variant==1:
                f.zero_()
            if variant==2:
                f[:,-1]=f[:,0]
                h.zero_()
            if variant==3:
                f.zero_()
                for i in range(min(f.shape)): f[i,i]=.5
                h.zero_()
                for i in range(min(h.shape)): h[i,i]=.5
            if variant==4:
                f.zero_()
                h.zero_()
            p=torch.randn(m,n,dtype=dtype)
            g=torch.randn_like(p)
            for x,y in [(p,g),(p,-g),(p,p),(p,-p),(p,g*0.),(p*0.,g),(p*1.e-5,g*100.)]:
                for allow in [0.,1.]:
                    cases+=1
                    u,v,agg,a,r=prepare(f,h,128.,x)
                    sol,nu,width=solve(x,y,(u,v,agg,a,r*allow))
                    xx,yy=x.double(),y.double()
                    scale=max(1.e-25,float(xx.norm()))
                    ref,cells=reference(xx,yy,f.double(),h.double(),128.,allow)
                    err=float((sol.double()-ref).norm())/scale
                    note("direction",err)
                    work=float((sol.double()*yy).sum().clamp_min(0.))/(scale*max(1.e-25,float(yy.norm())))
                    note("positive_work",work)
                    note("width",width)
                    note("excess_length",(float(sol.double().norm())/scale-1.))
                    assert err<tol and work<tol,(dtype,m,n,variant,cases,err,work)
                    base=torch.randn_like(x)*.01
                    realized=((base+sol)-base).double()
                    bd=bound(realized,xx,yy,cells,float(nu))/scale
                    actual=float((realized-ref).norm())/scale
                    assert actual<=bd+2.e-10,(actual,bd,cases)
                    note("bound_after_rounding",bd)
                    note("distance_after_rounding",actual)
                    if allow:
                        swapped=solve(x.T,y.T,prepare(-h,f,128.,x.T))[0].T
                        rotation=float((swapped.double()-sol.double()).norm())/scale
                        note("transpose_with_sign",rotation)
                        assert rotation<tol
                        if variant==4:
                            original=descent(x,y,None)[0]
                            err0=float((original.double()-sol.double()).norm())/scale
                            note("no_history",err0)
                            assert err0<tol
                    elif variant==3:
                        old=descent(x,y,factors(f,h,128.,x))[0]
                        delta=float((old.double()-sol.double()).norm())/scale
                        note("zero_allowance",delta)
                        assert delta<tol
    return dict(count=cases,**errors)


def geometries():
    m,n=4,4096
    shares=[1./(m*n),(n-1)/(m*n),(m-1)/(m*n),(m-1)*(n-1)/(m*n)]
    w=[64.,32.,32.,0.]
    old_sq=sum(r/(1.+a)**2 for r,a in zip(shares,w))
    matrix=torch.zeros(m,n,dtype=torch.float64)
    f=matrix[:,:1].clone()
    h=matrix.T[:,:1].clone()
    f[0]=h[0]=.5
    plan=prepare(f,h,128.,matrix)
    # Summing over all matrix units is equivalent to the Frobenius trace.
    a=torch.zeros_like(matrix)
    a[0,:]+=32.
    a[:,0]+=32.
    assert abs(float((1./(1.+a)).square().mean())-old_sq)<1.e-13
    out={}
    for label,pos in [('balanced',None),('short_only',(0,1)),('long_only',(1,0)),
                      ('intersection',(0,0)),('orthogonal',(1,1))]:
        p=matrix.clone()
        if pos is None:
            p.fill_(1./math.sqrt(m*n))
        else:
            p[pos]=1.
        prev=descent(p,-p,factors(f,h,128.,p))[0]
        new=solve(p,-p,plan)[0]
        def energy(d):
            return float((a*d.square()).sum())
        out[label]=dict(previous=float(prev.norm()),candidate=float(new.norm()),
                        previous_cost=energy(prev),candidate_cost=energy(new))
        assert float(new.norm())<=1.+1.e-10
    assert abs(out['balanced']['candidate']-1.)<1.e-12
    assert out['short_only']['candidate_cost']>out['short_only']['previous_cost']
    return dict(short=1./m,long=1./n,intersection=1./(m*n),old_mean_square=old_sq,
                old_rms=math.sqrt(old_sq),examples=out)


def training():
    torch.manual_seed(69344)
    def weights():
        return [torch.nn.Parameter(torch.randn(*s)*.03) for s in [(12,5),(7,4,2,2),(3,),(1,16),(16,4)]]
    p=weights()
    ref=copy.deepcopy(p)
    a=OverlapMatrix(p,lr=.01,condition=True,coefficient=.5)
    b=ContinualMatrix(ref,lr=.01,condition=True,coefficient=.5)
    grad=[torch.randn_like(x) for x in p]
    def cycle(o,params,j):
        o.param_groups[0]['lr']=0. if j==0 else .01
        old=[] if j else [x.detach().clone() for x in params]
        for x,v in zip(params,grad,strict=True):
            x.grad=v
        o.step()
        if not j: assert all(torch.equal(x,y) for x,y in zip(params,old,strict=True))
        o.zero_grad(set_to_none=True)
    for j in range(64):
        cycle(a,p,j)
        cycle(b,ref,j)
    assert all(torch.equal(x,y) for x,y in zip(p,ref,strict=True))
    mem=a.finish_task()
    assert mem==b.finish_task()
    for j in range(4):
        cycle(a,p,j)
        cycle(b,ref,j)
    delta=float(sum((x.detach()-y.detach()).square().sum() for x,y in zip(p,ref)).sqrt())
    assert delta>0. and torch.equal(p[2],ref[2])
    restore=copy.deepcopy(p)
    load=OverlapMatrix(restore)
    load.load_state_dict(copy.deepcopy(a.state_dict()))
    for j in range(4,9):
        cycle(a,p,j)
        cycle(load,restore,j)
    assert all(torch.equal(x,y) for x,y in zip(p,restore,strict=True))
    assert a.finish_task()==load.finish_task()
    new=p[:2]+[torch.nn.Parameter(torch.randn(6,9))]
    o=a.rebind(new)
    for x in new:x.grad=torch.randn_like(x)
    o.step()
    assert o.last[0].shape==(2,8)
    used=o.finish_task()
    return dict(shared_first=True,restored=True,after_first_bytes=mem,changed_by=delta,rebound_bytes=used)


if __name__=="__main__":
    signal.alarm(180)
    torch.set_num_threads(1)
    start=time.monotonic()
    audit={"geometry":geometries(),"float64":checks(torch.float64),"float32":checks(torch.float32),
           "state":training()}
    data=json.dumps(audit,indent=2,allow_nan=False)+'\n'
    assert len(data.encode())<1000000
    (root/"audit.json").write_text(data)
    print(data,round(time.monotonic()-start,2))
