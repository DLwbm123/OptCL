"""Enumerate faces in low dimension and compare actual Adam histories without changing g or v."""
from itertools import product
from copy import deepcopy
from pathlib import Path
import math
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from response_optimizer.carryover import project,join,Observe,factors


def exact(u,r,a):
    idx=np.flatnonzero(r*u>0)
    best=None
    for choose in product([False,True],repeat=len(idx)):
        active=idx[np.array(choose,dtype=bool)]
        y=u.copy()
        y[idx]=0.
        residual=a*np.maximum(r*u,0.).sum()
        if active.size:
            mult=max(0.,(r[active]@u[active]-residual)/(r[active]@r[active]))
            y[active]=u[active]-mult*r[active]
        if np.maximum(r*y,0.).sum()>residual+1.e-10:
            continue
        if best is None or np.linalg.norm(u-y)<np.linalg.norm(u-best):
            best=y
    return best


def projection():
    rng=np.random.default_rng(784008)
    bound=0.
    for i in range(240):
        u,r=rng.normal(size=(2,7))
        a=rng.choice([0.,.01,.2,.5,.87,1.,rng.random()])
        if i%5==0:
            r[0]=0.
        if i%11==0:
            r[:]=0.
        if i%13==0:
            r=np.sign(u)
        x,log=project(torch.tensor(u),torch.tensor(r),a)
        err=np.linalg.norm(exact(u,r,a)-x.numpy())
        bound=max(bound,err)
        assert err<1.e-9 and log["error"]<1.e-10
        assert log["cost"]<=log["positive_cost"]+1.e-11<=log["full_cost"]+2.e-11
    print("enumerated 240 faces problems, maximum error",bound)
    for dtype in (torch.float32,torch.float64):
        u=torch.randn(1<<17,dtype=dtype)
        r=torch.logspace(-7,1,len(u),dtype=dtype)
        for a in (0.,1.e-6,.0001,.08,.3,.95,1.):
            _,audit=project(u,r,a)
            assert audit["error"]<3.e-6,audit["error"]


def simulate(dtype,zero,t,steps):
    params=[torch.nn.Parameter(torch.randn(i,11,dtype=dtype)) for i in (3,4,5,7)]
    opt=torch.optim.Adam(params,lr=.002,betas=(.86,.983),foreach=True)
    for _ in range(t):
        for p in params:
            p.grad=torch.randn_like(p)
        opt.step()
    groups=[params[:2],[params[2]],[params[3]]]
    with torch.no_grad():
        proposal=join(params)
        for p in params:
            p.add_(.01*torch.randn_like(p))
    fractions=[.07,.51,1.]
    obs=Observe(groups,opt,proposal,fractions)
    r=obs.r
    z=[]
    for u,q,a in zip((-obs.m/obs.scale).split(obs.sizes),r.split(obs.sizes),fractions):
        z.append(project(u,q,a)[0])
    changed=-torch.cat(z)*obs.scale
    shadows=[]
    for alternate in (torch.zeros_like(changed),changed):
        alt=deepcopy(opt)
        group=alt.param_groups[0]["params"]
        for p,v in zip(group,alternate.split([p.numel() for p in params])):
            alt.state[p]["exp_avg"].copy_(v.view_as(p))
        shadows.append((alt,group))
    with opt.register_step_post_hook(obs.step):
        for j in range(steps):
            for i,p in enumerate(params):
                p.grad=torch.zeros_like(p) if zero else torch.randn_like(p)
                for _,ps in shadows:
                    ps[i].grad=p.grad.clone()
            opt.step()
            for alt,_ in shadows:
                alt.step()
            if zero and not j:
                f,e=factors(t,1,*obs.args)
                assert (obs.accum*obs.scale/f-1).abs().max()<2.e-6
    result=obs.finish(opt)
    plain,modified=[join(group) for _,group in shadows]
    error=0.
    for items,key in ((params,"old"),(shadows[1][1],"projected")):
        step=join(items)-plain
        for d,q,s in zip(step.split(obs.sizes),r.split(obs.sizes),result):
            err=abs(float((q*d).sum().detach())-s[key])
            error=max(error,err)
            assert s["cost"]<=s["positive_cost"]+1.e-6 and s["max_ratio"]<1.00001
            assert s["positive"]<=s["cap"]*1.00001
            assert s["projected_positive"]<=s["projected_cap"]*1.00001
            assert err<(1.e-12 if dtype==torch.float64 else 2.e-6),err
    return error


if __name__=="__main__":
    torch.manual_seed(122124)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    projection()
    for dtype in (torch.float32,torch.float64):
        vals=[simulate(dtype,zero,t,n) for zero in (False,True)
              for t in (1,7,36,504) for n in (1,6,36)]
        print("fixed-gradient Adam, 24 histories",dtype,max(vals))
