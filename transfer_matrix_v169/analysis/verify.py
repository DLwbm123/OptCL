"""Verify algebra on synthetic matrices only. Dense enumeration is never a training path."""
import itertools
import json
from pathlib import Path
import numpy as np
from joint import inner,merge,metric,quartic,solve,Sketch
from spectral import scalar


def dense(blocks,steps,eta,penalty):
    """Construct the entire Hessian and enumerate all active segment endpoints."""
    n=sum(g.size for g,w,l,r in blocks)
    channels=[]
    Q=np.zeros((n,n))
    force=np.concatenate([(-eta*g).ravel() for g,*_ in blocks])
    offset=0
    for (g,w,left,right),q in zip(blocks,steps,strict=True):
        m,p=g.shape
        part=slice(offset,offset+m*p)
        inv=np.linalg.inv(q.m)
        Q[part,part]=np.kron(inv,np.eye(p))
        P=np.eye(p)
        if right is not None:
            v=right.basis
            P-=v@v.T
            B=np.kron(np.eye(m),v.T)
            R=np.kron(inv,np.eye(v.shape[1]))
            z=(w@v-right.targets)*(right.weights/right.weights.max())
            channels.append((part,B,R,np.linalg.solve(R,z.ravel())))
        if left is not None:
            u=left.basis
            B=np.kron(u.T,P)
            R=np.kron(np.linalg.inv(u.T@q.m@u),np.eye(p))
            z=(left.weights/left.weights.max())[:,None]*((u.T@w-left.targets.T)@P)
            channels.append((part,B,R,np.linalg.solve(R,z.ravel())))
        offset+=m*p
    b=np.linalg.solve(Q,force)
    target=b@force
    if target==0:
        return b,1.,0.
    dim=n+sum(np.linalg.norm(c)>1e-14 for _,_,_,c in channels)
    H=np.zeros((dim,dim))
    H[:n,:n]=Q
    index=n
    for mask,B,R,c in channels:
        a=np.zeros((len(c),dim))
        a[:,mask]=B
        if np.linalg.norm(c)>1e-14:
            a[:,index]=c
            index+=1
        H+=penalty*a.T@R@a
    v=np.zeros(dim)
    v[:n]=force
    for face in itertools.product([0,1,-1],repeat=dim-n):
        # -1 is an interior variable; other values are prescribed endpoints.
        free=list(range(n))+[n+j for j,t in enumerate(face) if t<0]
        z=np.zeros(dim)
        z[n:]=np.maximum(0,face)
        M=H[np.ix_(free,free)]
        col=v[free,None]
        kkt=np.block([[M,-col],[col.T,np.zeros((1,1))]])
        try:
            sol=np.linalg.solve(kkt,np.r_[-(H@z)[free],target])
        except np.linalg.LinAlgError:
            continue
        z[free]=sol[:-1]
        res=H@z-sol[-1]*v
        if any((t==-1 and not -1e-9<=z[n+j]<=1+1e-9) or (t==0 and res[n+j]<-1e-9)
               or (t==1 and res[n+j]>1e-9) for j,t in enumerate(face)):
            continue
        gap=2*(z[:n]-b)@Q@(z[:n]-b)+z@H@z-z[:n]@Q@z[:n]-b@(H[:n,:n]-Q)@b
        # The initial loss must also optimize the segment coordinate.
        for mask,B,R,c in channels:
            a=B@b[mask]
            if c@R@c>0:
                s=np.clip(-(a@R@c)/(c@R@c),0.,1.)
                gap+=penalty*(a@R@a-(a+s*c)@R@(a+s*c))
        return z[:n],float(sol[-1]),float(gap)
    raise AssertionError("no feasible face")


def test():
    rng=np.random.default_rng(495901)
    normal=lambda *shape:rng.standard_normal(shape)
    orth=lambda m,k:np.linalg.qr(normal(m,k),mode="reduced")[0]
    err={}
    def update(name,v):
        err[name]=max(err.get(name,0.),float(abs(v)))
    counts={"none":0,"partial":0,"full":0}
    examples=0
    for trial in range(60):
        eta=.08
        penalty=[.1,1.,4.][trial%3]
        variant=("exact","short","corrected")[trial//2%3]
        blocks=[]
        rotated=[]
        mapping=[]
        for j,(m,n) in enumerate([(4,6),(3,4),(2,5)]):
            w=normal(m,n)
            g=normal(m,n)
            if trial==0 or (j==0 and trial%9==3):
                g.fill(0.)
            l=r=None
            # Four channels at most. Last matrix has no prior anchors.
            if j<2 and trial%7!=0:
                a=np.array([3.,1.])
                u=orth(m,2)
                v=orth(n,2)
                scale=[0.,.002,.3,2.][trial%4]
                if trial%5!=2:
                    l=Sketch(u,w.T@u+scale*normal(n,2),a)
                if trial%5!=3:
                    r=Sketch(v,w@v+scale*normal(m,2),a)
            blocks.append((g,w,l,r))
            o,p=orth(m,m),orth(n,n)
            mapping.append((o,p))
            ll=None if l is None else Sketch(o@l.basis,p@l.targets,l.weights)
            rr=None if r is None else Sketch(p@r.basis,o@r.targets,r.weights)
            rotated.append((o@g@p.T,o@w@p.T,ll,rr))
        x,alpha,steps=solve(blocks,eta,penalty,variant)
        assert 1-1e-8<=alpha<=1+penalty+1e-8
        x0,a0,gap=dense(blocks,steps,eta,penalty)
        examples+=1
        update("dense_step",np.linalg.norm(np.concatenate([u.ravel() for u in x])-x0))
        update("multiplier",alpha-a0)
        update("work",sum(inner(q.g,z-q.b) for q,z in zip(steps,x)))
        update("bound_violation",max(gap,0.))
        transformed,aa,_=solve(rotated,eta,penalty,variant)
        update("equivariance_multiplier",aa-alpha)
        for z,y,(o,p),q in zip(x,transformed,mapping,steps):
            update("equivariance_step",np.linalg.norm(y-o@z@p.T))
            for i,b,h,r in q.channels():
                d=inner(h,r)
                s=0 if not d else np.clip(-alpha*inner(b,h)/d,0.,1.)
                counts["none" if s==0 else "full" if s==1 else "partial"]+=1
                if i==0:
                    W=(q.left.weights/q.left.weights.max())[:,None]
                else:
                    W=q.right.weights/q.right.weights.max()
                before=inner(h,h/W)
                after=inner(h-s*r*W,h/W-s*r)
                update("segment_violation",max(0.,after-before))
    # Check the stored anchor identity across rank-limited merges.
    for rank in [2,5,9]:
        ref=None
        for _ in range(12):
            w=normal(4,9)
            v=orth(9,3)
            H=v@v.T
            F=w@H
            if ref is not None:
                H+=(ref.basis*ref.weights)@ref.basis.T
                F+=(ref.targets*ref.weights)@ref.basis.T
            ref=merge(ref,w,v,rank)
            u=ref.basis
            update("stream_basis",np.linalg.norm(H@u-u*ref.weights))
            update("stream_anchor",np.linalg.norm(F@u-ref.targets*ref.weights))
            update("stream_residual",np.linalg.norm((w@H-F)@u-ref.residual(w)*ref.weights))
    # A common zero-debt case must give the closed-form initial allocation.
    g=normal(5,10)
    w=normal(5,10)
    v=orth(10,3)
    mem=Sketch(v,w@v,np.ones(3))
    x,a,qs=solve([(g,w,None,mem)],.1,1.)
    q=qs[0]
    frac=inner(g@v,q.b@v)/inner(g,q.b)
    update("zero_drift",a-1/(1-.5*frac))
    for v in [np.zeros((3,5)),np.eye(5),np.diag([1.,.1,.001]),normal(13,21)]:
        eig=np.linalg.eigvalsh(metric(v))
        assert eig.min()>0 and eig.max()<=1+1e-10
    # When a single protected subspace covers everything, equality can cancel shrinkage.
    full=Sketch(np.eye(10),w.copy(),np.ones(10))
    x,a,qs=solve([(g,w,None,full)],.1,1.)
    update("full_coverage_identity",np.linalg.norm(x[0]-qs[0].b))
    assert max(err.values())<1e-8 and min(counts.values())>0
    # A separate approximation audit. These errors are not KKT tolerances.
    scale=[]
    for m in (8,64,192,512):
        for share in (1/m,.5,1.):
            v=np.full(m,(1-share)*m/(m-1))
            v[0]=m*share
            g=np.diag(np.sqrt(v))
            p=np.diag(metric(g,"short"))
            improved=np.diag(metric(g,"corrected"))
            init,refined=scalar(v,np.sum(v**4)**.25*(1+1e-12),quartic)
            update("polynomial",np.max(np.abs(improved-refined)))
            ref=quartic(v)
            scale.append(dict(width=m,leading_share=share,
                         metric_max_abs=float(np.max(np.abs(p-ref))),
                         step_relative=float(np.sqrt(np.sum(v*(p-ref)**2)/np.sum(v*ref**2))),
                         before_refinement=float(np.sqrt(np.sum(v*(init-ref)**2)/np.sum(v*ref**2))),
                         corrected_relative=float(np.sqrt(np.sum(v*(improved-ref)**2)/np.sum(v*ref**2)))))
    # Additional spectra are a numerical stress test, never model training.
    probes=[]
    for m in (64,192,512,2048,8192):
        delta=[]
        for i in range(32):
            v=np.exp(rng.normal(0,.25+i*.2,m))
            v=m*v/v.sum()
            _,z=scalar(v,np.sum(v**4)**.25*(1+1e-12),quartic)
            assert z.min()>0 and z.max()<=1+1e-10
            target=quartic(v)
            delta.append(float(np.sqrt(np.sum(v*(z-target)**2)/np.sum(v*target**2))))
        probes.append(dict(width=m,median=float(np.median(delta)),maximum=max(delta)))
    assert max(err.values())<1e-8
    return dict(seed=495901,kind="algebra_only",cases=examples,faces=counts,
                maximum_error=err,approximation=scale,lognormal_spectra=probes)


if __name__=="__main__":
    data=test()
    print(data)
    Path(__file__).with_name("checks.json").write_text(json.dumps(data,indent=2)+"\n")
