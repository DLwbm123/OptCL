"""Dense optimality, sharp-face, writeback, duplicate-event and restore checks."""
from copy import deepcopy
import torch
from optimizer import SegmentMetric,AdaptiveMetric,trust,radius_for,assess,op

torch.set_num_threads(1)
torch.manual_seed(71316)
def sample(m,n):
    return torch.randn(m,n,dtype=torch.double)


def full(m,n,a,b):
    return torch.kron(a@a.T,torch.eye(n,dtype=a.dtype))+torch.kron(torch.eye(m,dtype=b.dtype),b@b.T)


peak=loose=0.
binding=singletons=0
for i in range(168):
    m,n=[(1,5),(6,1),(3,3),(5,8),(8,3),(9,3),(6,8)][i%7]
    d=sample(m,n)
    h=sample(m,n)*(0.,.00001,.1,.5,1.,6.)[i%6]
    if i%17==0:
        d.zero_()
    old=(sample(m,3),sample(n,2))
    new=(sample(m,2),sample(n,4))
    if i%4==0:
        old[0][:,1]=old[0][:,0]
    if i%8==0:
        new[1].zero_()
    if i%13==0:
        old[1].zero_()
    lam=(.025,3.,128.,1.,700.)[i%5]
    radius=radius_for(d,h)
    z,mu=trust(d,old,new,lam,radius)
    unit=d.norm().clamp_min(1.e-20)
    A=lam*full(m,n,*old)
    B=lam*full(m,n,*new)
    I=torch.eye(m*n,dtype=d.dtype)
    S=I+A+B
    Z=-A@d.flatten()
    if radius>0.:
        # Independent solution in the full vector space with direct linear solves.
        ref=torch.linalg.solve(S,Z)
        if ref.norm()>radius:
            left,right=0.,float(Z.norm()/radius)
            for _ in range(68):
                mid=(left+right)*.5
                if torch.linalg.solve(S+mid*I,Z).norm()>radius:
                    left=mid
                else:
                    right=mid
            ref=torch.linalg.solve(S+right*I,Z)
            binding+=1
    else:
        singletons+=1
        ref=torch.zeros_like(Z)
    ref=ref.reshape_as(d)
    delta=float((z-ref).norm()/unit)
    peak=max(peak,delta)
    assert delta<5.e-10 and z.norm()<=radius+1.e-10*unit
    # Perturb a solution and use deliberately poor multipliers.
    approx=z+.001*sample(m,n)
    bound,*_=assess(d,approx,old,new,lam,radius,.4*mu)
    actual=(approx-ref).norm()/unit
    loose=max(loose,float(actual-bound))
    assert actual<=bound+2.e-10
    cert=assess(d,z,old,new,lam,radius,mu)
    assert cert[0]<1.e-6 and cert[1]<1.e-8 and cert[2]<1.e-8
    assert torch.allclose(op(d,old).flatten(),full(m,n,*old)@d.flatten(),atol=2.e-12)
assert binding>30 and singletons>20
print(168,"dense solves,",binding,"binding,",singletons,"singletons, peak deviation",peak,"undercoverage",loose)


def params(origin):
    return [torch.nn.Parameter(x.detach().clone()) for x in origin]


def restore(previous,opt,opts):
    ps=params(previous)
    op=SegmentMetric(ps,**opts)
    op.load_state_dict(deepcopy(opt.state_dict()))
    return ps,op


recoveries=steps=accepted=rejected=0
for dtype in (torch.float32,torch.float64):
    for count in (2,17,49):
        opts=dict(phase_steps=count,span=3,rank=3,prior=0.,condition=True)
        a=params([torch.randn(*shape,dtype=dtype) for shape in ((12,9),(7,2,3,3),(7,),(2,1))])
        first=params(a)
        control=AdaptiveMetric(first,span=3,rank=3,prior=0.,condition=True)
        ma=SegmentMetric(a,**opts)
        b=params(a)
        mb=SegmentMetric(b,**dict(opts,phase_steps=None))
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
            assert sa["segment"]==sb["segment"] and len(sa["segment"])==(3 if phase else 0)
            assert sa["prior_stats"]==sb["prior_stats"]
            assert all(torch.equal(x,y) and torch.equal(x,z) for x,y,z in zip(a,b,before,strict=True))
            for r in sa["segment"]:
                record=dict(zip(sa["segment_fields"],r,strict=True))
                largest=max(record[k] for k in ("bound","excess","increase"))
                if record["accepted"]:
                    assert largest<=.0005
                    accepted+=1
                else:
                    assert record["moved"]==0. and record["result"]==record["length"]
                    assert largest>.0005
                    rejected+=1
            a,ma=restore(a,ma,opts)
            recoveries+=1

assert accepted+rejected==54 and accepted>=44
print(steps,"time steps,",recoveries,"reloads,",accepted,"accepted,",rejected,"rejected. Both readout orders agree.")
